"""Step 4 - top-down sub-modelling (global-local), per Lau & Chiang (2026) Sec. 8.6.2.1:
a finer local model is cut out of its parent, and the parent's temperature is interpolated onto every cut face as a
Dirichlet condition.  Checks at every level:
  * cut distance: the local result must not change when the cut faces are moved further out (halo study);
  * energy balance: heat leaving through the cut faces = power generated inside the local box, and the parent's power
    in the same box is the same.
Levels:
  tile   : one 100.8 um tile + halo, die layers between the middle of the micro-bump layer and the middle of the memory Si,
           homogenised layers, cell power at region resolution (rows x regions, from run_heatmaps) for the hottest tile;
  region : one region between two nTSV columns (12.6 um) x 16 rows + halo, with the PDN metal explicit:
           Ru BPR rails, slit nTSVs (Mo + SiO2 liner, rectangle w_out x l_out along the rail), BM1 straps; the rest homogenised;
  cell   : 3 x 3 nand2_x1 cells (centre = hottest cell), the full FEOL voxel geometry of keff.py (6 nm voxels):
           BPR, VBPR, BOX, gates, S/D contacts, nanosheets; power in the nanosheets.
"""
import os, sys, json, time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from femcore import TensorFEM, lines, UM
import stack as st, fem_package as fp

TILE, NT, D = 100.8, 10, st.DIE_HALF
ROW, CPP, CELLW = 0.144, 0.042, 0.126


def parent_interp(x, y, z, G):
    return RegularGridInterpolator((x, y, z), G, bounds_error=False, fill_value=None)


class Local:
    """Generic local box: tensor mesh, per-element kz / kxy / q, Dirichlet on all six faces from a parent interpolator."""
    def __init__(self, x, y, z):
        self.f = TensorFEM(x, y, z)
        self.x, self.y, self.z = self.f.x, self.f.y, self.f.z
        self.kz = np.zeros(self.f.nel); self.kxy = np.zeros(self.f.nel); self.q = np.zeros(self.f.nel)

    def solve(self, interp, method="auto"):
        f = self.f
        f.assemble(self.kxy, self.kz)
        p = f.mesh.p / UM
        bnd = np.where((f.ix == 0) | (f.ix == len(self.x) - 1) | (f.iy == 0) | (f.iy == len(self.y) - 1) |
                       (f.iz == 0) | (f.iz == len(self.z) - 1))[0]
        f.factor(bnd, method)
        g = interp(p[:, bnd].T)
        rhs = f.load(self.q)
        T = f.solve(rhs, g)
        self.T = T
        self.P_in = float((self.q * f.vol).sum())
        self.Q_out = f.dirichlet_flux(T, rhs)
        self.G = f.grid(T)
        for a in ("_lu", "_ml", "_S", "_A", "K", "H", "basis", "b0"):     # free the factorisation and matrices
            if hasattr(f, a):
                setattr(f, a, None)
        return T

    def interp(self):
        return parent_interp(self.x, self.y, self.z, self.G)


def stack_layers(L, z0, z1):
    return [l for l in L if l["z1"] > z0 + 1e-9 and l["z0"] < z1 - 1e-9]


def zlines_for(L, z0, z1, n_override=None):
    zs = [z0]
    for l in stack_layers(L, z0, z1):
        a, b = max(l["z0"], z0), min(l["z1"], z1)
        n = (n_override or {}).get(l["name"], max(l["n"], 2))
        zs += list(np.linspace(a, b, n + 1)[1:])
    return np.array(zs)


def fill_stack(loc, L):
    f = loc.f
    for l in L:
        m = (f.zc > l["z0"]) & (f.zc < l["z1"])
        ins = m & (np.abs(f.xc) <= l["half"]) & (np.abs(f.yc) <= l["half"])
        loc.kz[ins] = l["kz"]; loc.kxy[ins] = l["kxy"]
        loc.kz[m & ~ins] = st.K_AIR; loc.kxy[m & ~ins] = st.K_AIR


# ---------------------------------------------------------------------------------------------------------------------
def tile_power_density(P, src):
    """W/um3 of each source role per tile (for halo regions)."""
    return src


def tile_level(pk, Gpar, P, src, tile, halo, preg=None):
    """tile = (i, j).  Returns the Local object and a summary."""
    i, j = tile
    x0, y0 = j * TILE - D, i * TILE - D
    L = pk.L
    lf = next(l for l in L if l.get("role") == "feol")
    zb = next(l for l in L if l.get("role") == "ubump"); zt = next(l for l in L if l["name"] == "Memory Si")
    z0, z1 = 0.5 * (zb["z0"] + zb["z1"]), 0.5 * (zt["z0"] + zt["z1"])
    xs = lines(np.array([x0 - halo, x0, x0 + TILE, x0 + TILE + halo]) if halo > 0 else np.array([x0, x0 + TILE]),
               ([max(int(np.ceil(halo / 10)), 1), 40, max(int(np.ceil(halo / 10)), 1)] if halo > 0 else [40]))
    ys = lines(np.array([y0 - halo, y0, y0 + TILE, y0 + TILE + halo]) if halo > 0 else np.array([y0, y0 + TILE]),
               ([max(int(np.ceil(halo / 10)), 1), 40, max(int(np.ceil(halo / 10)), 1)] if halo > 0 else [40]))
    zs = zlines_for(L, z0, z1, {"Memory Si": 4, "Micro-bumps + underfill": 2, "Logic BEOL": 3, "Memory BEOL": 3})
    loc = Local(xs, ys, zs)
    fill_stack(loc, L)
    f = loc.f
    # sources: per tile uniform (global densities), the target tile's FEOL at region resolution if preg is given
    ti = np.floor((f.yc + D) / TILE).astype(int); tj = np.floor((f.xc + D) / TILE).astype(int)
    indie = (np.abs(f.xc) < D) & (np.abs(f.yc) < D)
    for role, Pt in src.items():
        if role == "substrate":
            continue
        l = next(l for l in L if l.get("role") == role)
        m = (f.zc > l["z0"]) & (f.zc < l["z1"]) & indie
        if not m.any():
            continue
        vol_t = TILE * TILE * l["t"] * UM ** 3                       # full tile volume of the layer
        loc.q[m] = Pt[ti[m], tj[m]] / vol_t
    if preg is not None:                                             # region-resolution cell power in the target tile
        Preg, xt = preg                                              # (rows, regions) W ; region edges in tile x (um)
        m = (f.zc > lf["z0"]) & (f.zc < lf["z1"]) & (ti == i) & (tj == j)
        # each element: average of the (row, region) power densities it covers (sub-sampled)
        e = np.where(m)[0]
        dx = np.diff(loc.x)[f.ie[e]]; dy = np.diff(loc.y)[f.je[e]]
        acc = np.zeros(len(e))
        ns = 8
        for a in range(ns):
            for b in range(ns):
                xx = f.xc[e] - x0 + (a + 0.5 - ns / 2) / ns * dx
                yy = f.yc[e] - y0 + (b + 0.5 - ns / 2) / ns * dy
                r = np.clip((yy / ROW).astype(int), 0, Preg.shape[0] - 1)
                g = np.clip(np.searchsorted(xt, xx) - 1, 0, Preg.shape[1] - 1)
                w = np.diff(xt)[g]
                acc += np.nan_to_num(Preg[r, g]) / (w * ROW)
        dens_cells = acc / ns ** 2                                   # W/um2
        other = (src["feol"][i, j] - P["cells"][i, j]) / (TILE * TILE)   # rails + VBPR, uniform
        scale = P["cells"][i, j] / np.nansum(Preg)                  # keep the tile total exactly
        loc.q[e] = (dens_cells * scale + other) / (lf["t"] * UM ** 3)
    T = loc.solve(parent_interp(pk.x, pk.x, pk.z, Gpar))
    # parent power in the same box (consistency)
    m = (f.zc > lf["z0"]) & (f.zc < lf["z1"]) & (ti == i) & (tj == j)
    Tf = T[f.mesh.t[:, m]].mean(axis=0)
    Tpar_tile = float(parent_interp(pk.x, pk.x, pk.z, Gpar)(np.c_[f.xc[m], f.yc[m], f.zc[m]]).mean())
    imax = np.argmax(Tf)
    summ = dict(tile=[int(i), int(j)], halo_um=halo, nodes=int(len(T)), P_in_W=loc.P_in, Q_out_W=loc.Q_out,
                energy_balance_rel=(loc.Q_out - loc.P_in) / loc.P_in,
                T_max_C=float(Tf.max()), T_mean_C=float(Tf.mean()), T_parent_mean_C=Tpar_tile,
                hot_xy_um=[float(f.xc[m][imax] - x0), float(f.yc[m][imax] - y0)])
    return loc, summ


# ---------------------------------------------------------------------------------------------------------------------
def region_level(pk, tile_loc, P, src, tile, col, row_c, halo_x, halo_y, n_rows=16, geom=None, ke=None, preg_val=None):
    """Region between nTSV columns col and col+1 of `tile`, rows row_c - n_rows/2 .. + n_rows/2, + halos (um)."""
    i, j = tile
    x0, y0 = j * TILE - D, i * TILE - D
    xc = np.array(geom["xc"]); s = geom["stagger"]
    # slit nTSV (bspdn_tiles/ntsv.py): Mo w x l (mean over the taper) + barrier + SiO2 liner, long axis along the rail (x)
    sw, sl_ = geom["w_mean"], geom["l_mean"]
    lin, bar = geom["liner"], geom["barrier"]
    ax_ = sl_ + 2 * (lin + bar)                                      # footprint along x
    a = sw + 2 * (lin + bar)                                         # footprint along y (across the rail)
    xa, xb = xc[col], xc[col + 1]
    X0, X1 = xa - halo_x, xb + halo_x
    r0, r1 = row_c - n_rows // 2, row_c + n_rows // 2
    Y0, Y1 = r0 * ROW - halo_y, r1 * ROW + halo_y
    L = pk.L
    # z: mid micro-bump .. mid memory BEOL, with BSM and FEOL split into sub-levels
    ub = next(l for l in L if l.get("role") == "ubump"); mb = next(l for l in L if l["name"] == "Memory BEOL")
    bsm = next(l for l in L if l.get("role") == "bsm"); tsi = next(l for l in L if l.get("role") == "tsi")
    fe = next(l for l in L if l.get("role") == "feol")
    z0, z1 = 0.5 * (ub["z0"] + ub["z1"]), 0.5 * (mb["z0"] + mb["z1"])
    t_bm1, t_strap = 0.412, 0.112
    t_bpr = 0.090
    zb = [z0, ub["z1"], bsm["z1"] - t_bm1, bsm["z1"] - t_strap, bsm["z1"], tsi["z1"], tsi["z1"] + t_bpr, fe["z1"]]
    zb += [l["z1"] for l in L if l["z1"] > fe["z1"] + 1e-9 and l["z1"] < z1 - 1e-9] + [z1]
    nz = [2, 3, 2, 1, 3, 2, 2] + [3] * (len(zb) - 8)
    zs = lines(np.array(zb), nz)
    # x lines: every nTSV and strap edge inside the box, 0.3 um elsewhere
    bx = {X0, X1}
    for c in xc:
        for net, off in (("vdd", -s / 2), ("vss", s / 2)):
            xt = c + off
            for e in (xt - ax_ / 2, xt + ax_ / 2, xt - 0.112, xt + 0.112):
                if X0 < e < X1:
                    bx.add(round(e, 6))
    bx = np.array(sorted(bx))
    xs = lines(bx, [max(0.4, (xb - xa) / 32)] * (len(bx) - 1))
    by = {Y0, Y1}
    for p in range(int(np.floor(Y0 / ROW)) - 1, int(np.ceil(Y1 / ROW)) + 2):
        for e in (p * ROW - 0.016, p * ROW + 0.016, p * ROW - a / 2, p * ROW + a / 2, (p + 0.5) * ROW):
            if Y0 < e < Y1:
                by.add(round(e, 6))
    by = np.array(sorted(by))
    ys = lines(by, [0.1] * (len(by) - 1))
    loc = Local(xs + x0, ys + y0, zs)
    fill_stack(loc, L)
    f = loc.f
    xl, yl = f.xc - x0, f.yc - y0                                   # tile-local coordinates
    # --- explicit metal ---
    kb = ke["bsm"]["P12.60"]["levels"]
    bm1 = next(v for v in kb if v["name"] == "BM1")
    rest = [v for v in kb if v["name"] != "BM1"]
    t_r = sum(v["t"] for v in rest); kz_r = t_r / sum(v["t"] / v["kz"] for v in rest)
    kxy_r = sum(v["t"] * (v["kx"] + v["ky"]) / 2 for v in rest) / t_r
    zr = (f.zc > bsm["z0"]) & (f.zc < bsm["z1"] - t_bm1)
    loc.kz[zr] = kz_r; loc.kxy[zr] = kxy_r
    zv = (f.zc > bsm["z1"] - t_bm1) & (f.zc < bsm["z1"] - t_strap)
    loc.kz[zv] = st.load_keff()["_materials"]["k"]["sio2"]; loc.kxy[zv] = loc.kz[zv]
    zsl = (f.zc > bsm["z1"] - t_strap) & (f.zc < bsm["z1"])
    k_sio2 = 1.4
    loc.kz[zsl] = k_sio2; loc.kxy[zsl] = k_sio2
    k_bm1 = 2.44e-8 * 300 / (0.419 * 0.112e-6)
    strap = np.zeros(f.nel, bool)
    for c in xc:
        for off in (-s / 2, s / 2):
            strap |= np.abs(xl - (c + off)) < 0.112
    loc.kz[zsl & strap] = k_bm1; loc.kxy[zsl & strap] = k_bm1
    # thinned Si with nTSVs
    zt_ = (f.zc > tsi["z0"]) & (f.zc < tsi["z1"])
    loc.kz[zt_] = 55.0; loc.kxy[zt_] = 55.0
    k_fill = geom["k_fill"]
    A_f = sw * sl_
    A_b = (sw + 2 * bar) * (sl_ + 2 * bar) - A_f
    A_l = ax_ * a - A_f - A_b
    kb_ = 20.0                                                       # TiN (only if barrier > 0)
    k_tsv_z = (A_f * k_fill + A_b * kb_ + A_l * 1.4) / (A_f + A_b + A_l)
    k_tsv_xy = 1.0 / ((A_f / k_fill + A_b / kb_ + A_l / 1.4) / (A_f + A_b + A_l))
    tsv = np.zeros(f.nel, bool)
    rowi = np.round(yl / ROW).astype(int)
    near_rail = np.abs(yl - rowi * ROW) < a / 2
    for c in xc:
        for parity, off in ((1, -s / 2), (0, s / 2)):                # Vdd rails odd -> c - s/2 ; Vss rails even -> c + s/2
            tsv |= near_rail & (rowi % 2 == parity) & (np.abs(xl - (c + off)) < ax_ / 2)
    loc.kz[zt_ & tsv] = k_tsv_z; loc.kxy[zt_ & tsv] = k_tsv_xy
    # FEOL: BPR level with Ru rails, then BOX + device homogenised
    zbp = (f.zc > fe["z0"]) & (f.zc < fe["z0"] + t_bpr)
    loc.kz[zbp] = 1.4; loc.kxy[zbp] = 1.4
    k_ru = 2.44e-8 * 300 / (0.7778 * 0.09e-6)
    rail = np.abs(yl - rowi * ROW) < 0.016
    loc.kz[zbp & rail] = k_ru; loc.kxy[zbp & rail] = k_ru
    zdv = (f.zc > fe["z0"] + t_bpr) & (f.zc < fe["z1"])
    mf = ke["memory_feol"]
    loc.kz[zdv] = mf["kz"]; loc.kxy[zdv] = mf["kxy"]
    # --- sources ---
    A_t = TILE * TILE
    ii, jj = tile
    dens_cells = (preg_val if preg_val is not None else P["cells"][ii, jj] / A_t)       # W/um2
    loc.q[zdv] = dens_cells / ((fe["z1"] - fe["z0"] - t_bpr) * UM ** 3)
    # rails: tile rail+VBPR loss per area, on the rail elements, profile ~ (x - mid)^2 between the taps (current ~ distance
    # from the middle of the segment); the integral of the profile over a segment is normalised per area
    pr = (P["rail"][ii, jj] + P["vbpr"][ii, jj]) / A_t
    e = np.where(zbp & rail)[0]
    seg = np.clip(np.searchsorted(xc, xl[e]) - 1, 0, len(xc) - 2)
    mid = 0.5 * (xc[seg] + xc[seg + 1])
    wprof = ((xl[e] - mid) / (0.5 * (xc[seg + 1] - xc[seg]))) ** 2
    vol = f.vol[e]
    box_area = (X1 - X0) * (Y1 - Y0)
    loc.q[e] = pr * box_area * wprof / (wprof * vol).sum()
    # nTSV loss: per nTSV
    n_tsv_tile = (len(geom["vdd_rails"]) + len(geom["vss_rails"])) * len(xc)
    e = np.where(zt_ & tsv)[0]
    if len(e):
        loc.q[e] = (P["ntsv"][ii, jj] / n_tsv_tile) * (box_area * n_tsv_tile / A_t) / f.vol[e].sum()
    # BM1 straps: 'bsm' component on the straps; vias + grid in the homogenised rest
    e = np.where(zsl & strap)[0]
    loc.q[e] = P["bsm"][ii, jj] / A_t * box_area / f.vol[e].sum()
    e = np.where(zr)[0]
    loc.q[e] = (P["via_bsm_grid"][ii, jj] + P["grid"][ii, jj]) / A_t * box_area / f.vol[e].sum()
    T = loc.solve(tile_loc.interp(), method="amg")
    # results in the core region (no halo)
    core = (xl > xa) & (xl < xb) & (yl > r0 * ROW) & (yl < r1 * ROW)
    mdv = zdv & core
    Te = T[f.mesh.t[:, mdv]].mean(axis=0)
    Tpar = tile_loc.interp()(np.c_[f.xc[mdv], f.yc[mdv], f.zc[mdv]])
    imax = np.argmax(Te)
    mr = zbp & rail & core
    Tr = T[f.mesh.t[:, mr]].mean(axis=0)
    mt = zt_ & tsv & core
    summ = dict(tile=[int(ii), int(jj)], columns=[float(xa), float(xb)], rows=[int(r0), int(r1)], halo_um=[halo_x, halo_y],
                nodes=int(len(T)), P_in_W=loc.P_in, Q_out_W=loc.Q_out, energy_balance_rel=(loc.Q_out - loc.P_in) / max(loc.P_in, 1e-30),
                T_device_max_C=float(Te.max()), T_device_mean_C=float(Te.mean()), T_parent_mean_C=float(Tpar.mean()),
                T_parent_max_C=float(Tpar.max()), dT_local_max_minus_parent_max_mK=float((Te.max() - Tpar.max()) * 1e3),
                T_rail_max_C=float(Tr.max()), T_ntsv_mean_C=float(T[f.mesh.t[:, mt]].mean()) if mt.any() else None,
                hot_xy_tile_um=[float(xl[mdv][imax]), float(yl[mdv][imax])])
    return loc, summ


# ---------------------------------------------------------------------------------------------------------------------
def cell_level(pk, reg_loc, P, tile, cell_xy, n_x=3, n_y=3, P_cell=None):
    """n_x x n_y cells centred on the cell that contains tile-local point cell_xy; FEOL voxel geometry of keff.py."""
    ii, jj = tile
    x0, y0 = jj * TILE - D, ii * TILE - D
    kc = np.load(os.path.join(HERE, "out", "feol_cell_k.npy"))       # 3 nm voxels: (42, 48, 60) = x, y, z
    kc = kc[::2, ::2, ::2]                                           # 6 nm voxels
    nxc, nyc, nzc = kc.shape
    L = pk.L
    tsi = next(l for l in L if l.get("role") == "tsi"); fe = next(l for l in L if l.get("role") == "feol")
    bl = next(l for l in L if l["name"] == "Logic BEOL")
    cx = np.floor(cell_xy[0] / CELLW) * CELLW; cy = np.floor(cell_xy[1] / ROW) * ROW
    X0 = cx - (n_x // 2) * CELLW; Y0 = cy - (n_y // 2) * ROW
    xs = X0 + np.linspace(0, n_x * CELLW, n_x * nxc + 1)
    ys = Y0 + np.linspace(0, n_y * ROW, n_y * nyc + 1)
    zf = np.linspace(fe["z0"], fe["z1"], nzc + 1)
    zs = np.concatenate([np.linspace(tsi["z0"], tsi["z1"], 6)[:-1], zf, np.linspace(fe["z1"], fe["z1"] + 0.3, 4)[1:]])
    loc = Local(xs + x0, ys + y0, zs)
    f = loc.f
    kfull = np.tile(kc, (n_x, n_y, 1))
    ke = st.load_keff()
    lb = ke["logic_beol"]
    zt_ = f.ke < 5
    zfe = (f.ke >= 5) & (f.ke < 5 + nzc)
    zbe = f.ke >= 5 + nzc
    loc.kz[zt_] = 55.0; loc.kxy[zt_] = 55.0
    kk = kfull[f.ie[zfe], f.je[zfe], f.ke[zfe] - 5]
    loc.kz[zfe] = kk; loc.kxy[zfe] = kk
    loc.kz[zbe] = lb["kz"]; loc.kxy[zbe] = lb["kxy"]
    # power: each cell's P_cell into its nanosheet voxels; rail loss per cell into the Ru voxels
    k_ns = st.load_keff()["_materials"]["k"]["nanosheet"]
    ns = zfe & np.isclose(np.r_[loc.kz], k_ns)
    k_ru = 2.44e-8 * 300 / (0.7778 * 0.09e-6)
    ru = zfe & np.isclose(loc.kz, k_ru)
    n_cells_box = n_x * n_y
    e = np.where(ns)[0]
    loc.q[e] = P_cell * n_cells_box / f.vol[e].sum()
    n_cells_tile = P["ncell"][ii, jj]
    e = np.where(ru)[0]
    loc.q[e] += (P["rail"][ii, jj] + P["vbpr"][ii, jj]) / n_cells_tile * n_cells_box / f.vol[e].sum()
    T = loc.solve(reg_loc.interp(), method="amg")
    xl, yl = f.xc - x0, f.yc - y0
    core = (xl > cx) & (xl < cx + CELLW) & (yl > cy) & (yl < cy + ROW)
    Tc = T[f.mesh.t[:, core & ns]].mean(axis=0)
    Tpar = reg_loc.interp()(np.c_[f.xc[core & zfe], f.yc[core & zfe], f.zc[core & zfe]])
    summ = dict(tile=[int(ii), int(jj)], cell_origin_um=[float(cx), float(cy)], cells=[n_x, n_y], nodes=int(len(T)),
                amg_iters=int(getattr(f, "amg_iters", 0)), P_in_W=loc.P_in, Q_out_W=loc.Q_out,
                energy_balance_rel=(loc.Q_out - loc.P_in) / loc.P_in,
                T_channel_max_C=float(Tc.max()), T_channel_mean_C=float(Tc.mean()), T_parent_mean_C=float(Tpar.mean()),
                self_heating_mK=float((Tc.max() - Tpar.mean()) * 1e3), P_cell_nW=float(P_cell * 1e9))
    return loc, summ
