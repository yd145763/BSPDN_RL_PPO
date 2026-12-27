"""
tilenet.py -- the electrical tile, written two ways from the same TileGeometry.

1) build_tile_netlist(): the FULL circuit element by element (every BPR segment between cell positions, one VBPR per cell
   and rail, every cell model, the BPR wire caps, every nTSV, the BSM straps, the global grid, the vias, the bumps).
   Owners: cells, VBPRs, wire caps and BPR segments belong to their row region "R<row>_<region>", everything on the
   backside (nTSVs, BSM, grid, bumps) to "top".  The hierarchical SPICE deck is generated from these owners, so each
   element is in exactly one place (no double-counted nTSVs, BSM or rails).
     rail_model "full" : each rail exists once (owned by the row above it); the row below reaches it through region
                         ports at its cell positions.  Exact.
     rail_model "half" : every row carries its own half of each of its two rails (2x resistance) and the halves meet
                         only at the nTSV taps -> each region is a 4-port (2-port at the tile edge).  The compact model;
                         exact when neighbouring rows draw the same current, approximate otherwise.
   Use it at validation scale (config.scaled), where ngspice can run it.

2) TileModel.characterize(): the fast reduced model used at full size.  At DC the Vdd and the Vss network are separate
   and every rail segment between two taps is a resistor chain loaded only by the cells, so it reduces EXACTLY to its two
   taps (Norton split of each cell current, and a closed-form voltage profile).  The remaining network (taps, nTSVs,
   BSM, grid) is solved sparsely and Kron-reduced onto the tile ports (grid strap ends at the tile edge + bumps):
        G_red v_p = J I_cell + i_ext          (per net)
        V_taps = -X v_p + y I_cell,  v_cell = W_vdd V_taps_vdd - W_vss V_taps_vss + w0 I_cell
   so the static drop of EVERY cell is available from the port voltages.  Dynamic: the tile's capacitance (cells C_int +
   wire caps) is attached as one rank-1 element distributed like the load current, and the intra-tile response is
   taken quasi-static (see domain.py).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from .circuit import Netlist
from .geometry import NETS, rail_net


def _k(x):
    return round(float(x), 6)


def backside_params(cfg):
    B, G = cfg.bsm, cfg.global_grid
    return dict(r_bsm=B.sheet_ohm_sq / B.width_um, r_gx=G.x_sheet_ohm_sq / G.x_width_um,
                r_gy=G.y_sheet_ohm_sq / G.y_width_um, r_via1=B.via_to_grid_ohm, r_via2=G.via_xy_ohm)


def _px():
    import parasitics as px                   # ../bspdn_hier/parasitics.py (on sys.path through pdk.py)
    return px


def _par(cfg):
    X = getattr(cfg, "parasitics", None)
    return X if (X is not None and X.enable) else None


def cap_flags(cfg):
    """(internal, external) multipliers from parasitics.cap_mode: internal = the cells' C_int, external = every other C."""
    mode = getattr(getattr(cfg, "parasitics", None), "cap_mode", "all")
    return {"all": (1.0, 1.0), "external": (0.0, 1.0), "internal": (1.0, 0.0), "none": (0.0, 0.0)}[mode]


def row_cap_per_um(cfg, sa, sb):
    """Vdd-Vss rail capacitance of one row per um.  parasitics.enable: BPR-BPR coupling by Hwang et al. (conformal mapping,
    ITF geometry); the BPR-to-device coupling is inside the cell (Liu et al. gate-to-BPR term), so it is not added here.
    Otherwise the earlier estimates of [wires]."""
    X = _par(cfg)
    if X:
        h, wb = cfg.pdk.row_height_um, cfg.pdk.bpr_width_um
        return _px().coplanar_pair_c_per_um(wb, h - wb, X.bpr_thickness_um, X.bpr_er)
    W = cfg.wires
    return W.c_bpr_pair_per_um + W.c_bpr_dev_per_um * (1.0 / sa + 1.0 / sb)


def backside_caps(geom, cfg, pdk):
    """Capacitances of the backside network of one tile (paper-based, see ../bspdn_hier/parasitics.py):
      'bsm'  : Vdd-Vss BSM strap coupling in every TSV column (Hwang et al.), lumped at the strap's rail nodes
      'gx'/'gy': coupling of neighbouring opposite-net global straps BM4 / BRDL (Hwang et al.), half at each strap end
      'ntsv' : network between every Vdd nTSV and its two Vss neighbours (rails p +- 1, same column), each nTSV giving half of
               its MOS capacitance to each pair (Bandyopadhyay et al.; Satheesh & Salman)
    Returns (caps, pairs, summary): caps = [(kind, node a, node b, C)], pairs = [(tap a, tap b, TSVPair)] (Vdd first)."""
    X = _par(cfg)
    caps, pairs, summ = [], [], {}
    if not X:
        return caps, pairs, summ
    px = _px()
    t, h, T = geom.tmpl, geom.h, geom.T
    B, G = cfg.bsm, cfg.global_grid
    # BSM straps (direction y): Vdd at x_c - s/2, Vss at x_c + s/2
    if geom.bsm_dir == "y" and t.stagger - B.width_um > 1e-6:
        cpu = px.coplanar_pair_c_per_um(B.width_um, t.stagger - B.width_um, X.bsm_thickness_um, X.bsm_er)
        summ["bsm_pair_fF_per_um"] = cpu * 1e15
        for j in range(len(geom.xc)):
            for p in geom.rails("vdd"):
                q = int(p) + 1 if int(p) + 1 <= geom.n_rows else int(p) - 1
                caps.append(("bsm", ("bsm", "vdd", j, "r", int(p)), ("bsm", "vss", j, "r", q), cpu * 2 * h / geom.rail_share(p)))
    # global straps: neighbours in each direction are opposite nets, pitch = spacing of the list
    for kind, straps, wdt, th, er in (("gx", geom.grid_x, G.x_width_um, X.grid_x_thickness_um, X.grid_x_er),
                                      ("gy", geom.grid_y, G.y_width_um, X.grid_y_thickness_um, X.grid_y_er)):
        if len(straps) < 2:
            continue
        pitch = straps[1][0] - straps[0][0]
        if pitch - wdt <= 1e-6:                                 # straps wider than their pitch (only in scaled test tiles)
            continue
        cpu = px.coplanar_pair_c_per_um(wdt, pitch - wdt, th, er)
        summ[f"{kind}_pair_fF_per_um"] = cpu * 1e15
        scale = len(straps) / (len(straps) - 1)                  # the pair across the tile edge, shared with the neighbour
        for k in range(len(straps) - 1):
            for e in (0.0, _k(T)):
                caps.append((kind, (kind, k, e), (kind, k + 1, e), 0.5 * cpu * T * scale))
    # nTSV pairs
    if X.ntsv_env != "none":
        N = cfg.ntsv
        pitch = float(np.hypot(t.stagger, h))
        pair = px.ntsv_pair(t.slit.w_mean, t.slit.l_mean, N.liner_nm, N.depth_um, pitch, cfg.pdk.vdd, X.ntsv_env,
                            X.si_na_cm3, X.fill_phi_m, 0.5, 0.5, shape="slit")
        summ.update(ntsv_pitch_um=pitch, ntsv_c_a_fF=pair.c_a * 1e15, ntsv_c_b_fF=pair.c_b * 1e15, ntsv_c_si_fF=pair.c_si * 1e15,
                    ntsv_r_si_kohm=pair.r_si / 1e3, ntsv_c_eq_fF=pair.c_eq_lf * 1e15, ntsv_note=pair.note)
        for j in range(len(geom.xc)):
            for p in geom.rails("vdd"):
                for q in (int(p) - 1, int(p) + 1):
                    if 0 <= q <= geom.n_rows:
                        # an edge rail belongs half to this tile: its pairs carry half the weight
                        wgt = 1.0 / max(geom.rail_share(p), geom.rail_share(q))
                        pairs.append((("tap", int(p), j), ("tap", q, j), pair, wgt))
    summ["c_bsm_F"] = sum(c for k, a, b, c in caps if k == "bsm")
    summ["c_grid_F"] = sum(c for k, a, b, c in caps if k in ("gx", "gy"))
    summ["c_ntsv_F"] = sum(w * pr.c_eq_lf for a, b, pr, w in pairs)
    return caps, pairs, summ


# =====================================================================================================================
# backside graph (shared by the full netlist and the reduced model)
# =====================================================================================================================
def backside_graph(geom, cfg):
    """Resistors of the nTSV / BSM / grid network of one tile, as (a, b, R, net) with node keys (tuples), plus the tap
    nodes of every rail and the ports.  Node keys:
        ("tap", p, j)          BPR rail p at the nTSV of column j
        ("bsm", net, ...)      a point on a BSM strap
        ("gx", k, x) / ("gy", m, y)   a point on a global strap
    Ports: dict name -> (node key, net, x, y)."""
    bp = backside_params(cfg)
    t = geom.tmpl
    E = []
    gx_pts = {k: set() for k in range(len(geom.grid_x))}
    gy_pts = {m: set() for m in range(len(geom.grid_y))}
    # nTSVs + BSM
    for net in NETS:
        rails = geom.rails(net)
        xt = geom.x_tap[net]
        if geom.bsm_dir == "y":
            for j, x in enumerate(xt):
                pts = [(p * geom.h, ("bsm", net, j, "r", int(p))) for p in rails]
                for k, (yk, n) in enumerate(geom.grid_x):
                    if n == net:
                        node = ("bsm", net, j, "g", k)
                        pts.append((yk, node))
                        E.append((node, ("gx", k, _k(x)), bp["r_via1"], net))
                        gx_pts[k].add(_k(x))
                pts.sort(key=lambda a: a[0])
                for (y0, a), (y1, b) in zip(pts[:-1], pts[1:]):
                    E.append((a, b, bp["r_bsm"] * (y1 - y0), net))
                for p in rails:
                    E.append((("tap", int(p), j), ("bsm", net, j, "r", int(p)), t.r_tsv * geom.rail_share(p), net))
        else:                                                       # BSM line under every rail, along x
            for p in rails:
                sh = geom.rail_share(p)
                pts = [(x, ("bsm", net, int(p), "t", j)) for j, x in enumerate(xt)]
                for m, (xm, n) in enumerate(geom.grid_y):
                    if n == net:
                        node = ("bsm", net, int(p), "g", m)
                        pts.append((xm, node))
                        E.append((node, ("gy", m, _k(p * geom.h)), bp["r_via1"] * sh, net))
                        gy_pts[m].add(_k(p * geom.h))
                pts.sort(key=lambda a: a[0])
                for (x0, a), (x1, b) in zip(pts[:-1], pts[1:]):
                    E.append((a, b, bp["r_bsm"] * sh * (x1 - x0), net))
                for j in range(len(xt)):
                    E.append((("tap", int(p), j), ("bsm", net, int(p), "t", j), t.r_tsv * sh, net))
    # global grid: crossings of same-net x- and y-straps
    for k, (yk, nx) in enumerate(geom.grid_x):
        for m, (xm, ny) in enumerate(geom.grid_y):
            if nx == ny:
                gx_pts[k].add(_k(xm)); gy_pts[m].add(_k(yk))
                E.append((("gx", k, _k(xm)), ("gy", m, _k(yk)), bp["r_via2"], nx))
    ports = {}
    for k, (yk, net) in enumerate(geom.grid_x):
        xs = sorted(gx_pts[k] | {0.0, _k(geom.T)})
        for a, b in zip(xs[:-1], xs[1:]):
            E.append((("gx", k, a), ("gx", k, b), bp["r_gx"] * (b - a), net))
        ports[f"GX{k}L"] = (("gx", k, 0.0), net, 0.0, yk)
        ports[f"GX{k}R"] = (("gx", k, _k(geom.T)), net, geom.T, yk)
    for m, (xm, net) in enumerate(geom.grid_y):
        ys = sorted(gy_pts[m] | {0.0, _k(geom.T)})
        for a, b in zip(ys[:-1], ys[1:]):
            E.append((("gy", m, a), ("gy", m, b), bp["r_gy"] * (b - a), net))
        ports[f"GY{m}B"] = (("gy", m, 0.0), net, xm, 0.0)
        ports[f"GY{m}T"] = (("gy", m, _k(geom.T)), net, xm, geom.T)
    for i, (bx, by, net) in enumerate(geom.bumps):
        m = next(m for m, (xm, n) in enumerate(geom.grid_y) if abs(xm - bx) < 1e-9 and n == net)
        ports[f"BUMP{i}"] = (("gy", m, _k(by)), net, bx, by)
    return E, ports


def _name(key, pre=""):
    return pre + "_".join(str(a).replace(".", "p").replace("-", "m") for a in key)


# =====================================================================================================================
# 1) full netlist
# =====================================================================================================================
def build_tile_netlist(geom, cfg, pdk, i_cell, amp_cell=0.0, wave=None, rail_model="full", pre="", nl=None,
                       testbench=True, cells=True):
    """Full circuit of one tile.  i_cell: DC current per cell (A); amp_cell * wave(t) is added.  testbench=True adds the
    bumps + package + ideal supply (a tile on its own); otherwise only the tile (ports exposed for a domain).
    Returns (Netlist, info) with info['cell_nodes'][(r, k)] = (Vdd pin node, Vss pin node) and info['ports']."""
    nl = nl or Netlist(f"tile {geom.tmpl.name}")
    t = geom.tmpl
    h, w, T = geom.h, geom.w, geom.T
    rb = pdk.r_bpr_per_um
    xs = geom.slot_x(np.arange(geom.n_slots))
    reg = geom.region_of_slot

    def region_at(x):
        return int(np.searchsorted(geom.xc, x))

    def rail_node(p, k=None, j=None, end=None, row=None):
        tag = (f"h{row}_" if rail_model == "half" else "")
        if j is not None:
            return f"{pre}r{p}t{j}"                                  # taps are shared by both halves
        if end is not None:
            return f"{pre}{tag}r{p}e{end}"
        return f"{pre}{tag}r{p}s{k}"

    # ---- BPR rails ------------------------------------------------------------------------------------------
    def write_rail(p, row_owner, half_row=None):
        net = rail_net(p)
        share = 2.0 if (rail_model == "half" or geom.rail_share(p) == 2.0) else 1.0
        pts = [(0.0, rail_node(p, end=0))] + [(float(x), rail_node(p, k=k, row=half_row)) for k, x in enumerate(xs)]
        pts += [(float(x), rail_node(p, j=j)) for j, x in enumerate(geom.x_tap[net])] + [(T, rail_node(p, end=1))]
        pts.sort(key=lambda a: a[0])
        for i, ((x0, a), (x1, b)) in enumerate(zip(pts[:-1], pts[1:])):
            if x1 - x0 < 1e-9:
                nl.r(f"{pre}bz{p}_{half_row}_{i}", a, b, 1e-6, f"R{row_owner}_{region_at(0.5 * (x0 + x1))}")
                continue
            nl.r(f"{pre}b{p}_{half_row}_{i}", a, b, rb * share * (x1 - x0), f"R{row_owner}_{region_at(0.5 * (x0 + x1))}")

    if rail_model == "full":
        for p in range(geom.n_rows + 1):
            write_rail(p, min(p, geom.n_rows - 1))
    else:
        for r in range(geom.n_rows):
            for p in geom.net_rail_of_row(r):
                write_rail(p, r, half_row=r)

    # ---- cells, VBPRs, wire caps ---------------------------------------------------------------------------
    cell_nodes = {}
    for r in range(geom.n_rows):
        pa, pb = geom.net_rail_of_row(r)
        hr = r if rail_model == "half" else None
        sa = 2.0 if (rail_model == "half" or geom.rail_share(pa) == 2) else 1.0
        sb = 2.0 if (rail_model == "half" or geom.rail_share(pb) == 2) else 1.0
        cw = row_cap_per_um(cfg, geom.rail_share(pa), geom.rail_share(pb)) * w
        for k in range(geom.n_slots):
            own = f"R{r}_{reg[k]}"
            a, b = rail_node(pa, k=k, row=hr), rail_node(pb, k=k, row=hr)
            nl.c(f"{pre}w{r}_{k}", a, b, cw * cap_flags(cfg)[1], own)
            if not cells or not geom.keep[r, k]:
                continue
            ca, cb, q = f"{pre}c{r}_{k}a", f"{pre}c{r}_{k}b", f"{pre}c{r}_{k}q"
            nl.r(f"{pre}va{r}_{k}", a, ca, pdk.r_vbpr, own)
            nl.r(f"{pre}vb{r}_{k}", b, cb, pdk.r_vbpr, own)
            nl.r(f"{pre}e{r}_{k}", ca, q, pdk.r_esr, own)
            nl.c(f"{pre}d{r}_{k}", q, cb, pdk.c_int * cap_flags(cfg)[0], own)
            nl.i(f"{pre}s{r}_{k}", ca, cb, i_cell, amp_cell, wave, own)
            cell_nodes[(r, k)] = (ca, cb)

    # ---- backside --------------------------------------------------------------------------------------------
    E, ports = backside_graph(geom, cfg)
    for i, (a, b, R, net) in enumerate(E):
        na = rail_node(a[1], j=a[2]) if a[0] == "tap" else _name(a, pre)
        nb = rail_node(b[1], j=b[2]) if b[0] == "tap" else _name(b, pre)
        nl.r(f"{pre}k{i}", na, nb, R, "top")
    # ---- backside capacitances (bspdn_hier/parasitics.py) ---------------------------------------------------
    nname = lambda key: rail_node(key[1], j=key[2]) if key[0] == "tap" else _name(key, pre)
    caps, pairs, _ = backside_caps(geom, cfg, pdk) if cap_flags(cfg)[1] else ([], [], {})
    for i, (kind, a, b, C) in enumerate(caps):
        nl.c(f"{pre}x{kind}{i}", nname(a), nname(b), C, "top")
    px = _px() if pairs else None
    for i, (a, b, pr, wgt) in enumerate(pairs):
        if wgt != 1.0:
            pr = px.TSVPair(pr.c_a * wgt, pr.c_b * wgt, pr.c_si * wgt, pr.r_si / wgt, pr.c_eq_lf * wgt, pr.note)
        px.stamp_ntsv_pair(lambda nm, x, y, v: nl.r(nm, x, y, v, "top"),
                           lambda nm, x, y, v: nl.c(nm, x, y, v, "top"),
                           f"{pre}n{i}", nname(a), nname(b), pr)
    pnodes = {k: (_name(v[0], pre), v[1], v[2], v[3]) for k, v in ports.items()}
    if testbench:
        add_package(nl, cfg, [(n, net) for k, (n, net, x, y) in pnodes.items() if k.startswith("BUMP")])
    return nl, dict(cell_nodes=cell_nodes, ports=pnodes)


def add_package(nl, cfg, bumps, pre=""):
    """bumps: list of (node, net).  Bump R+L to a package node per net, package R+L to the ideal supply."""
    P = cfg.package
    for i, (n, net) in enumerate(bumps):
        nl.branch(f"{pre}bmp{i}", n, f"{pre}pkg_{net}", P.r_bump, P.l_bump)
    nl.branch(f"{pre}pkgvdd", f"{pre}pkg_vdd", "0", P.r_pkg, P.l_pkg, cfg.pdk.vdd)
    nl.branch(f"{pre}pkgvss", f"{pre}pkg_vss", "0", P.r_pkg, P.l_pkg, 0.0)
    if P.c_pkg > 0:
        nl.r(f"{pre}pkgcr", f"{pre}pkg_vdd", f"{pre}pkg_cm", P.r_c_pkg)
        nl.c(f"{pre}pkgc", f"{pre}pkg_cm", f"{pre}pkg_vss", P.c_pkg)


# =====================================================================================================================
# 2) reduced model
# =====================================================================================================================
@dataclass
class TileModel:
    tmpl: object
    n_cells: int
    c_tile: float                          # F, cells + wire caps
    ports: dict                            # net -> list of (port name, x, y)
    G: dict                                # net -> (np, np) reduced conductance
    J: dict                                # net -> (np,) port injection per A of cell current (Vdd: negative)
    X: dict                                # net -> sparse? dense (n_taps, np)
    y: dict                                # net -> (n_taps,)
    Wc: dict                               # net -> sparse (n_cells, n_taps): cell rail voltage from tap voltages
    rho: dict                              # net -> (n_cells,) rail drop term per A of cell current
    cell_rk: np.ndarray                    # (n_cells, 2) row, slot of every cell
    r_vbpr: float
    mon: np.ndarray = None                 # indices (into cells) of the monitor cells
    Mv: dict = field(default_factory=dict) # net -> (n_mon, np) monitor cell voltage from port voltages
    mv0: np.ndarray = None                 # (n_mon,) per A of cell current
    extract: dict = field(default_factory=dict)

    def cell_voltages(self, vp, I_cell, cells=None):
        """Vdd-Vss voltage at every cell (or the given cell indices) for port voltages vp[net] and cell current."""
        out = 0.0
        for net, sgn in (("vdd", 1.0), ("vss", -1.0)):
            vt = -self.X[net] @ vp[net] + self.y[net] * I_cell
            W = self.Wc[net] if cells is None else self.Wc[net][cells]
            rho = self.rho[net] if cells is None else self.rho[net][cells]
            out = out + sgn * (W @ vt + rho * I_cell)
        return out - 2 * self.r_vbpr * I_cell

    def monitor_voltages(self, vp, I_cell):
        """Monitor-cell voltages; vp[net] may be (np,) or (np, steps) and I_cell scalar or (steps,)."""
        return self.Mv["vdd"] @ vp["vdd"] - self.Mv["vss"] @ vp["vss"] + np.multiply.outer(self.mv0, I_cell)


def _rail_reduction(geom, p, cells_x, rb_eff):
    """Exact reduction of one rail onto its taps.  cells_x: x of the cells on the rail (sorted).
    Returns per cell: (left tap j or -1, right tap j or -1, weight left, weight right, rho), and the per-tap injection
    (current drawn at each tap per A of cell current) and the conductances of the interior segments."""
    xt = geom.x_tap[rail_net(p)]
    nt = len(xt)
    seg = np.searchsorted(xt, cells_x)                          # 0 .. nt
    jl = np.where(seg > 0, seg - 1, -1)
    jr = np.where(seg < nt, seg, -1)
    wl = np.zeros(len(cells_x)); wr = np.zeros(len(cells_x)); rho = np.zeros(len(cells_x))
    inj = np.zeros(nt)
    for s in range(nt + 1):
        m = seg == s
        if not m.any():
            continue
        x = cells_x[m]
        if 0 < s < nt:                                          # interior: taps at both ends
            xa, xb = xt[s - 1], xt[s]
            L = xb - xa
            a = (xb - x) / L; b = (x - xa) / L
            wl[m], wr[m] = a, b
            inj[s - 1] += a.sum(); inj[s] += b.sum()
            # rho(x_i) = r/L [ (xb - x_i) * sum_{x_j<=x_i}(x_j - xa) + (x_i - xa) * sum_{x_j>x_i}(xb - x_j) ]
            u = x - xa; v = xb - x
            cu = np.cumsum(u); cv = np.cumsum(v[::-1])[::-1]
            cv_next = np.concatenate([cv[1:], [0.0]])
            rho[m] = rb_eff / L * (v * cu + u * cv_next)
        else:                                                   # edge: open end at the tile edge, one tap
            if s == 0:
                xb = xt[0]; d = xb - x; wr[m] = 1.0; inj[0] += m.sum()
            else:
                xa = xt[-1]; d = x - xa; wl[m] = 1.0; inj[-1] += m.sum()
            # drop at x_i = r * sum_j min(d_i, d_j)   (d = distance from the tap)
            order = np.argsort(d)
            ds = d[order]
            n = len(ds)
            csum = np.cumsum(ds)
            val = np.empty(n)
            val[:] = csum + ds * (n - 1 - np.arange(n))            # sum_{j<=i} d_j + d_i * (#j > i)
            r_ = np.empty(n); r_[order] = val
            rho[m] = rb_eff * r_
    g_seg = [1.0 / (rb_eff * (xt[s] - xt[s - 1])) for s in range(1, nt)]
    return jl, jr, wl, wr, rho, inj, g_seg


def characterize(geom, cfg, pdk, monitor_stride=None, monitors_per_region=None):
    """Build the reduced TileModel of one template (see module docstring).  Fast: sparse solves on ~10^4 nodes."""
    S = cfg.sim
    stride = monitor_stride or S.monitor_row_stride
    nmr = monitors_per_region or S.monitors_per_region
    E, ports = backside_graph(geom, cfg)
    rk = np.argwhere(geom.keep)                                  # (n_cells, 2): row, slot (row-major order)
    n_cells = len(rk)
    cx = geom.slot_x(rk[:, 1])
    res = dict(G={}, J={}, X={}, y={}, Wc={}, rho={}, ports={})
    for net in NETS:
        sgn = -1.0 if net == "vdd" else 1.0                      # cells draw from Vdd, return into Vss
        nodes = {}
        def nid(key):
            if key not in nodes:
                nodes[key] = len(nodes)
            return nodes[key]
        rows, cols, vals = [], [], []
        def g(a, b, val):
            ia, ib = nid(a), nid(b)
            rows.extend([ia, ib, ia, ib]); cols.extend([ia, ib, ib, ia]); vals.extend([val, val, -val, -val])
        for (a, b, R, n) in E:
            if n == net:
                g(a, b, 1.0 / R)
        b_inj = {}
        cell_rows = []          # (cell index, tap left node, tap right node, wl, wr, rho)
        for p in geom.rails(net):
            sh = geom.rail_share(p)
            rb_eff = pdk.r_bpr_per_um * sh
            # cells on this rail: rows p-1 (top rail of it) and p (bottom rail)
            sel = np.zeros(n_cells, bool)
            for r in geom.rows_of_rail(p):
                sel |= rk[:, 0] == r
            idx = np.where(sel)[0]
            order = np.argsort(cx[idx], kind="stable")
            idx = idx[order]
            jl, jr, wl, wr, rho, inj, g_seg = _rail_reduction(geom, p, cx[idx], rb_eff)
            for s, gs in enumerate(g_seg):
                g(("tap", int(p), s), ("tap", int(p), s + 1), gs)
            for j, v in enumerate(inj):
                key = ("tap", int(p), j)
                nid(key)
                b_inj[key] = b_inj.get(key, 0.0) + sgn * v
            cell_rows.append((idx, p, jl, jr, wl, wr, rho))
        N = len(nodes)
        Gm = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
        b = np.zeros(N)
        for key, v in b_inj.items():
            b[nodes[key]] += v
        plist = [(nm, x, y) for nm, (key, n, x, y) in ports.items() if n == net]
        pidx = np.array([nodes[ports[nm][0]] for nm, _, _ in plist])
        mask = np.ones(N, bool); mask[pidx] = False
        iidx = np.where(mask)[0]
        Gii = Gm[iidx][:, iidx].tocsc()
        Gip = Gm[iidx][:, pidx].toarray()
        Gpi = Gm[pidx][:, iidx]
        Gpp = Gm[pidx][:, pidx].toarray()
        lu = spla.splu(Gii)
        Xi = lu.solve(Gip)
        yi = lu.solve(b[iidx])
        Gred = Gpp - Gpi @ Xi
        Jred = b[pidx] - Gpi @ yi
        # taps only (rows of X for the tap nodes)
        taps = sorted([k for k in nodes if k[0] == "tap"], key=lambda k: (k[1], k[2]))
        tpos = {k: i for i, k in enumerate(taps)}
        inv = np.empty(N, int); inv[iidx] = np.arange(len(iidx))
        tnode = np.array([nodes[k] for k in taps])
        assert mask[tnode].all(), "a tap node is a port?"
        X = Xi[inv[tnode]]; y = yi[inv[tnode]]
        Wr, Wcol, Wv = [], [], []
        rho_all = np.zeros(n_cells)
        for (idx, p, jl, jr, wl, wr, rho) in cell_rows:
            for jj, ww in ((jl, wl), (jr, wr)):
                ok = jj >= 0
                Wr += list(idx[ok]); Wcol += [tpos[("tap", int(p), int(j))] for j in jj[ok]]; Wv += list(ww[ok])
            rho_all[idx] = sgn * rho                              # Vdd: V = interp - rho I ; Vss: V = interp + rho I
        Wc = sp.coo_matrix((Wv, (Wr, Wcol)), shape=(n_cells, len(taps))).tocsr()
        res["G"][net], res["J"][net], res["X"][net], res["y"][net] = Gred, Jred, X, y
        res["Wc"][net], res["rho"][net], res["ports"][net] = Wc, rho_all, plist
    # capacitance of the tile: cells (C_int incl. gate-to-BPR) + BPR rail pairs + backside (BSM, grid, nTSV pairs at low f)
    c_w = sum(row_cap_per_um(cfg, geom.rail_share(geom.net_rail_of_row(r)[0]), geom.rail_share(geom.net_rail_of_row(r)[1]))
              for r in range(geom.n_rows)) * geom.T
    _, _, cb = backside_caps(geom, cfg, pdk)
    c_back = cb.get("c_bsm_F", 0.0) + cb.get("c_grid_F", 0.0) + cb.get("c_ntsv_F", 0.0)
    fi, fe = cap_flags(cfg)
    tm = TileModel(geom.tmpl, n_cells, fi * n_cells * pdk.c_int + fe * (c_w + c_back), res["ports"], res["G"], res["J"], res["X"], res["y"],
                   res["Wc"], res["rho"], rk, pdk.r_vbpr, extract=geom.extract())
    # monitors: every stride-th row (and the last), nmr cells per region spread over its placed cells
    mrows = sorted(set(range(0, geom.n_rows, stride)) | {geom.n_rows - 1})
    mon = []
    row_start = np.searchsorted(rk[:, 0], np.arange(geom.n_rows + 1))
    for r in mrows:
        ids = np.arange(row_start[r], row_start[r + 1])
        regs = geom.region_of_slot[rk[ids, 1]]
        for j in range(geom.n_col + 1):
            q = ids[regs == j]
            if len(q):
                mon += list(q[np.unique(np.linspace(0, len(q) - 1, nmr).round().astype(int))])
    tm.mon = np.array(sorted(set(mon)))
    tm.extract["c_budget_F"] = dict(cells=n_cells * pdk.c_int, cells_gate_to_bpc=n_cells * pdk.c_int_parts.get("bpc", 0.0),
                                    bpr_rails=c_w, bsm=cb.get("c_bsm_F", 0.0), grid=cb.get("c_grid_F", 0.0),
                                    ntsv_lowfreq=cb.get("c_ntsv_F", 0.0))
    tm.extract["parasitics"] = cb
    for net in NETS:
        Wm = tm.Wc[net][tm.mon]
        tm.Mv[net] = -(Wm @ tm.X[net])
    tm.mv0 = (tm.Wc["vdd"][tm.mon] @ tm.y["vdd"] + tm.rho["vdd"][tm.mon]) \
        - (tm.Wc["vss"][tm.mon] @ tm.y["vss"] + tm.rho["vss"][tm.mon]) - 2 * pdk.r_vbpr
    return tm
