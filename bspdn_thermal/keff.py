"""Step 2 - effective thermal conductivity of the thin mixed layers, from small detailed unit cells.

Method (imec, Oprins et al. ITherm 2022 Fig. 7-8; Exploring Efficient Thermal Management ... BSPDN, Fig. 3): a periodic unit
cell of the real geometry is meshed with voxels, a temperature difference is put across two opposite faces (the other faces
adiabatic), and k_eff = Q L / (A dT).  Done for z (through-plane) and x, y (in-plane).
Solver: finite volumes on the voxel grid (harmonic-mean face conductance), sparse direct / AMG.

Geometry and materials come from the GT2N ITF (GAA_PDK/GT2N/nxtgrd/GT2.itf) and bspdn_tiles/config.toml:
  * metal k from the ITF sheet resistance by Wiedemann-Franz, k = L0 T / rho, rho = RPSQ x THICKNESS (vias: RPV x AREA / h).
    This carries the size effect of the narrow lines that imec Fig. 9 shows (capped at bulk Cu, 400 W/mK).
  * SiO2 (ER 3.9) 1.4 W/mK [I]; low-k (ER 2.4-2.5) 0.3 W/mK (est.); ER-7 spacer / SiN 1.5 W/mK (est.)
  * thinned Si (0.30 um, the slit nTSV depth of Zhao et al. TED 2024) 0.5 x 110 = 55 W/mK: imec [I] finds Si k drops by
    about 2x below ~1 um; bulk 110 [SH].
  * nTSV: Mo-filled slit (bspdn_tiles/ntsv.py), fill k by Wiedemann-Franz from the size-effect Mo resistivity, SiO2 liner.
  * routing density of the front BEOL 40 % per layer and 10 % of the min-pitch crossings carry a via: est.
usage: python keff.py  -> out/keff.json, figs/keff_unitcells.png
"""
import os, json, re, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
L0, T0 = 2.44e-8, 300.0
K = dict(sio2=1.4, lowk=0.3, sin=1.5, si_thin=55.0, si=110.0, cu_bulk=400.0, nanosheet=15.0, tin=20.0, ub=60.0, uf=4.3)
SRC = dict(sio2="[I]", lowk="est.", sin="est.", si_thin="[I] x [SH]", si="[SH]", nanosheet="est. (imec Fig. 9 trend)",
           tin="est.", ub="[SH]", uf="[SH]")
F_LINE, VIA_USE = 0.40, 0.10       # est.


def read_itf(path):
    txt = open(path).read()
    L = []
    for kind, name, body in re.findall(r"^(DIELECTRIC|CONDUCTOR|VIA)\s+(\w+)\s*\{([^}]*)\}", txt, re.M):
        d = dict(re.findall(r"(\w+)\s*=\s*([\w.]+)", body))
        L.append((kind, name, {k: (float(v) if re.match(r"^[\d.]+$", v) else v) for k, v in d.items()}))
    return L


def find_itf():
    for p in [os.environ.get("GT2_ITF", ""), "/tmp/pdk/GAA_PDK/GT2N/nxtgrd/GT2.itf"]:
        if p and os.path.exists(p):
            return p
    import zipfile
    z = zipfile.ZipFile(os.path.join(os.path.dirname(HERE), "GAA_PDK.zip"))
    os.makedirs("/tmp/pdk", exist_ok=True)
    return z.extract("GAA_PDK/GT2N/nxtgrd/GT2.itf", "/tmp/pdk")


def k_wf(rho):
    return min(L0 * T0 / rho, K["cu_bulk"])


# ----------------------------------------------------------------------------------------------------------------------
def solve_voxels(k, d, axis):
    """k: (nx, ny, nz) conductivity, d = (dx, dy, dz) in um. T = 1 on the low face, 0 on the high face of `axis`,
    adiabatic elsewhere. Returns k_eff along axis."""
    sh = k.shape
    N = k.size
    idx = np.arange(N).reshape(sh)
    rows, cols, vals = [], [], []
    diag = np.zeros(N); rhs = np.zeros(N)
    for ax in range(3):
        area = np.prod([d[a] for a in range(3) if a != ax])
        sl_a = [slice(None)] * 3; sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, sh[ax] - 1); sl_b[ax] = slice(1, sh[ax])
        ka, kb = k[tuple(sl_a)], k[tuple(sl_b)]
        g = area / (d[ax] / 2 / ka + d[ax] / 2 / kb)
        ia, ib = idx[tuple(sl_a)].ravel(), idx[tuple(sl_b)].ravel(); g = g.ravel()
        rows += [ia, ib]; cols += [ib, ia]; vals += [-g, -g]
        np.add.at(diag, ia, g); np.add.at(diag, ib, g)
        if ax == axis:
            for face, Tb in ((0, 1.0), (sh[ax] - 1, 0.0)):
                s = [slice(None)] * 3; s[ax] = face
                gb = (area / (d[ax] / 2 / k[tuple(s)])).ravel()
                ii = idx[tuple(s)].ravel()
                np.add.at(diag, ii, gb); np.add.at(rhs, ii, gb * Tb)
    A = sp.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(N)]), np.concatenate(cols + [np.arange(N)]))), shape=(N, N))
    if N < 40000:
        T = spla.spsolve(A.tocsc(), rhs)
    else:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(A)
        T = ml.solve(rhs, tol=1e-10, accel="cg", maxiter=500)
    T = T.reshape(sh)
    s = [slice(None)] * 3; s[axis] = 0
    area = np.prod([d[a] for a in range(3) if a != axis])
    Q = (area / (d[axis] / 2 / k[tuple(s)]) * (1.0 - T[tuple(s)])).sum()
    Lax = sh[axis] * d[axis]
    A_tot = np.prod([sh[a] * d[a] for a in range(3) if a != axis])
    return Q * Lax / A_tot


def keff3(k, d):
    return [solve_voxels(k, d, ax) for ax in range(3)]


# ----------------------------------------------------------------------------------------------------------------------
def line_via_cell(t_c, t_v, w, f_line, k_line, k_diel_c, k_diel_v, via_area=0.0, f_via=0.0, k_via=1.0, along="x", max_vox=4e5):
    """One routing level: lines of width w at density f_line (pitch w/f_line) in the bottom t_c, a via layer of thickness
    t_v above with one square via (area via_area) per cell giving area fraction f_via.  Lines along x (or y)."""
    p = w / f_line
    s = np.sqrt(via_area) if f_via > 0 else 0.0
    Lx = via_area / (f_via * p) if f_via > 0 else 2 * p
    h = min(w, s) / 4 if s > 0 else w / 4
    nz_c, nz_v = 6, (6 if t_v > 0 else 0)
    while (Lx / h) * (p / h) * (nz_c + nz_v) > max_vox:
        h *= 1.25
    nx, ny = max(int(round(Lx / h)), 2), max(int(round(p / h)), 2)
    dx, dy = Lx / nx, p / ny
    k = np.empty((nx, ny, nz_c + nz_v))
    k[:, :, :nz_c] = k_diel_c
    nw = max(int(round(w / dy)), 1)
    k[:, :nw, :nz_c] = k_line
    if nz_v:
        k[:, :, nz_c:] = k_diel_v
        if f_via > 0:
            nsx, nsy = int(round(s / dx)), int(round(s / dy))
            if nsx >= 1 and nsy >= 1:
                k[:nsx, :min(nsy, nw), nz_c:] = k_via        # on the line
    # non-uniform dz: two sub-layers
    t = t_c + t_v
    # map to uniform voxels in z by giving each sub-layer the same count and scaling: use separate dz via stretching
    dz_c, dz_v = t_c / nz_c, (t_v / nz_v if nz_v else 0)
    # solve with uniform dz by converting to equivalent conductivity in a stretched z (k_z scales with dz_ref/dz)
    dz_ref = t / (nz_c + nz_v)
    scale = np.concatenate([np.full(nz_c, dz_ref / dz_c), np.full(nz_v, dz_ref / dz_v) if nz_v else []])
    # in-plane fluxes scale with layer thickness: k_xy * (dz / dz_ref); through-plane: k_z * (dz_ref / dz)
    kz_ = k * scale[None, None, :]
    kxy_ = k / scale[None, None, :]
    kx = solve_voxels(kxy_, (dx, dy, dz_ref), 0)
    ky = solve_voxels(kxy_, (dx, dy, dz_ref), 1)
    kz = solve_voxels(kz_, (dx, dy, dz_ref), 2)
    if along == "y":
        kx, ky = ky, kx
    return dict(t=t, kx=kx, ky=ky, kz=kz, f_line=f_line, f_via=f_via, vox=int(k.size))


def combine(levels):
    t = np.array([l["t"] for l in levels])
    kz = t.sum() / (t / np.array([l["kz"] for l in levels])).sum()
    kx = (t * np.array([l["kx"] for l in levels])).sum() / t.sum()
    ky = (t * np.array([l["ky"] for l in levels])).sum() / t.sum()
    return dict(t_um=float(t.sum()), kz=float(kz), kx=float(kx), ky=float(ky), kxy=float((kx + ky) / 2))


def diel_k(er):
    return K["sio2"] if er >= 3.5 and er < 5 else (K["sin"] if er >= 5 else K["lowk"])


# ----------------------------------------------------------------------------------------------------------------------
def front_beol(itf):
    """M0..M13 + RDL (+ the VSD contact level) of GT2N, one unit cell per level, levels in series."""
    lay = {n: (kind, p) for kind, n, p in itf}
    names = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10", "M11", "M12", "M13", "RDL"]
    vias = {kind_p["FROM"]: (n, kind_p) for kind, n, kind_p in itf if kind == "VIA"}
    out = []
    # contact level (VSD_diel): vias VSD/VG from the device to M0
    _, vd = lay["VSD_diel"]; _, vv = lay["VSD"] if "VSD" in lay else (None, None)
    a_vsd = 0.000156
    f = VIA_USE * a_vsd / ((0.012 / F_LINE) * 0.042)
    rho = 36.86 * a_vsd * 1e-12 / (vd["THICKNESS"] * 1e-6)
    out.append(dict(name="VSD", **line_via_cell(1e-4, vd["THICKNESS"], 0.012, F_LINE, K["sio2"], K["sio2"], diel_k(vd["ER"]),
                                                a_vsd, f, k_wf(rho))))
    for i, m in enumerate(names):
        _, c = lay[m]; _, d = lay[m + "_diel"]
        t_c, t_v = c["THICKNESS"], d["THICKNESS"] - c["THICKNESS"]
        k_line = k_wf(c["RPSQ"] * c["THICKNESS"] * 1e-6)
        kdl = diel_k(d["ER"])
        via = None
        if i + 1 < len(names):
            via = next((vp for kind, vn, vp in itf if kind == "VIA" and vp.get("FROM") == m and vp.get("TO") == names[i + 1]), None)
            if via is None:
                via = next((vp for kind, vn, vp in itf if kind == "VIA" and vp.get("FROM") == names[i + 1] and vp.get("TO") == m), None)
        if via and t_v > 0:
            p_lo = c["WMIN"] / F_LINE
            _, c2 = lay[names[i + 1]]
            p_hi = c2["WMIN"] / F_LINE
            f_via = VIA_USE * via["AREA"] / (p_lo * p_hi)
            k_via = k_wf(via["RPV"] * via["AREA"] * 1e-12 / (t_v * 1e-6))
            r = line_via_cell(t_c, t_v, c["WMIN"], F_LINE, k_line, kdl, kdl, via["AREA"], f_via, k_via, along="x" if i % 2 == 0 else "y")
        else:
            r = line_via_cell(t_c, max(t_v, 0), c["WMIN"], F_LINE, k_line, kdl, kdl, along="x" if i % 2 == 0 else "y")
        out.append(dict(name=m, k_line=k_line, **r))
    return out


def feol_cell(itf, with_bpr=True):
    """Device level + BOX + BPR of one nand2_x1 cell footprint (3 CPP x 1 row): gates (along y, CPP 42 nm), S/D contacts,
    3 nanosheets, spacers; below them the BOX and the Ru BPR (half a rail on each row edge) with one VBPR."""
    lay = {n: p for kind, n, p in itf}
    h = 0.003
    cpp, row, wcell = 0.042, 0.144, 0.126
    t_bpr, t_box, t_dev = lay["BPR"]["THICKNESS"], lay["BOX_diel"]["THICKNESS"], lay["GATE"]["THICKNESS"]
    nx, ny = int(round(wcell / h)), int(round(row / h))
    nzb, nzx, nzd = int(round(t_bpr / h)), int(round(t_box / h)), int(round(t_dev / h))
    if not with_bpr:
        nzb = 0
    nz = nzb + nzx + nzd
    k = np.full((nx, ny, nz), K["sio2"])
    k_ru = k_wf(lay["BPR"]["RPSQ"] * t_bpr * 1e-6)
    k_gate = k_wf(lay["GATE"]["RPSQ"] * t_dev * 1e-6)
    k_sd = k_wf(lay["SDCON"]["RPSQ"] * lay["SDCON"]["THICKNESS"] * 1e-6)
    hw = int(round(lay["BPR"]["WMIN"] / 2 / h))
    if with_bpr:
        k[:, :hw, :nzb] = k_ru; k[:, ny - hw:, :nzb] = k_ru
        # one VBPR (area 1.65e-4 um2 ~ 13 nm square) per cell through the BOX, on the Vdd rail
        nv = max(int(round(np.sqrt(0.000165) / h)), 1)
        k[nx // 2:nx // 2 + nv, :nv, nzb:nzb + nzx] = k_wf(32.0 * 0.000165e-12 / (t_box * 1e-6))
    z0 = nzb + nzx
    k[:, :, z0:] = K["sin"]                                     # spacer / gate dielectric background
    ya, yb = int(round(0.03 / h)), int(round(0.114 / h))        # active (nanosheet) band of the row, est.
    for g in range(3):
        x0 = int(round(g * cpp / h))
        ng = int(round(0.015 / h))
        k[x0:x0 + ng, :, z0:] = k_gate                          # gate line along y
        xs = int(round((g * cpp + 0.0285 - 0.0075) / h))
        k[xs:xs + ng, ya:yb, z0 + 4:] = k_sd                    # S/D contact
    for zs in (0.006, 0.024, 0.042):                            # 3 nanosheets 5 nm thick along x
        iz = z0 + int(round(zs / h))
        k[:, ya:yb, iz:iz + 2] = np.where(k[:, ya:yb, iz:iz + 2] == k_gate, k_gate, K["nanosheet"])
    kx, ky, kz = keff3(k, (wcell / nx, row / ny, h))
    return dict(t=nz * h, kx=kx, ky=ky, kz=kz, kxy=(kx + ky) / 2, k_ru=k_ru, k_gate=k_gate, k_sdcon=k_sd, vox=int(k.size)), k


def pillar_cell(t, pitch_x, pitch_y, r, liner, barrier, k_fill, k_host, k_liner=K["sio2"], k_bar=K["tin"], h=None):
    """Cylindrical pillar (fill + barrier + liner) through a host layer of thickness t; one pillar per pitch_x x pitch_y."""
    R = r + barrier + liner
    h = h or R / 6
    nx, ny = int(round(pitch_x / h)), int(round(pitch_y / h))
    nz = 1                                  # prismatic pillar: the field does not depend on z
    x = (np.arange(nx) + 0.5) * pitch_x / nx - pitch_x / 2
    y = (np.arange(ny) + 0.5) * pitch_y / ny - pitch_y / 2
    rr = np.hypot(*np.meshgrid(x, y, indexing="ij"))
    k2 = np.full((nx, ny), k_host)
    k2[rr < R] = k_liner; k2[rr < r + barrier] = k_bar; k2[rr < r] = k_fill
    k = np.repeat(k2[:, :, None], nz, axis=2)
    kx, ky, kz = keff3(k, (pitch_x / nx, pitch_y / ny, t / nz))
    f = (k2 == k_fill).mean()
    return dict(t=t, kx=kx, ky=ky, kz=kz, kxy=(kx + ky) / 2, f_fill=float(f), vox=int(k.size),
                kz_rule_of_mixtures=float((k2).mean()))


def slit_cell(t, pitch_x, pitch_y, w, l, liner, barrier, k_fill, k_host, k_liner=K["sio2"], k_bar=K["tin"], h=None,
              stagger=None):
    """Slit nTSVs (fill w x l + barrier + liner, long axis along x = the rail) through a host layer of thickness t.
    stagger None: one slit per pitch_x x pitch_y cell.  stagger s: the template unit cell, pitch_x x 2 rows (pitch_y = row),
    the Vdd slit on one rail at x_c - s/2 and the Vss slit on the next rail at x_c + s/2 (periodic images included)."""
    wo, lo = w + 2 * (barrier + liner), l + 2 * (barrier + liner)
    h = h or min(wo / 4, 0.01)
    Ly = pitch_y if stagger is None else 2 * pitch_y
    nx, ny = int(round(pitch_x / h)), max(int(round(Ly / h)), 8)
    x = (np.arange(nx) + 0.5) * pitch_x / nx
    y = (np.arange(ny) + 0.5) * Ly / ny
    X, Y = np.meshgrid(x, y, indexing="ij")
    k2 = np.full((nx, ny), k_host)
    cen = [(pitch_x / 2, Ly / 2)] if stagger is None else [(pitch_x / 2 - stagger / 2, 0.0), (pitch_x / 2 + stagger / 2, pitch_y)]
    for (x0, y0) in cen:
        dx = np.abs(X - x0); dx = np.minimum(dx, pitch_x - dx)
        dy = np.abs(Y - y0); dy = np.minimum(dy, Ly - dy)
        k2[(dx < lo / 2) & (dy < wo / 2)] = k_liner
        k2[(dx < l / 2 + barrier) & (dy < w / 2 + barrier)] = k_bar
        k2[(dx < l / 2) & (dy < w / 2)] = k_fill
    kx, ky, kz = keff3(k2[:, :, None], (pitch_x / nx, Ly / ny, t))
    return dict(t=t, kx=kx, ky=ky, kz=kz, kxy=(kx + ky) / 2, f_fill=float((k2 == k_fill).mean()), vox=int(k2.size),
                f_cond=float(((k2 == k_fill) | (k2 == k_bar)).mean()) if barrier > 0 else float((k2 == k_fill).mean()),
                kz_rule_of_mixtures=float(k2.mean()), k_fill=float(k_fill))


def tsi_ntsv_table(h=0.005):
    """Thinned Si + slit nTSV, one entry per template of bspdn_tiles (pitch x slit size), with the template geometry
    (pitch x 2 rows, Vdd / Vss slits staggered) and the depth / liner / Mo of config.toml [ntsv]."""
    import sys
    tiles = os.path.join(os.path.dirname(HERE), "bspdn_tiles")
    sys.path.insert(0, tiles)
    from bspdn_tiles import config as bc, templates as bt, ntsv as nt
    cfg = bc.load_config(os.path.join(tiles, "config.toml"))
    row = cfg.pdk.row_height_um
    der = bc.check_grid(cfg, row, cfg.pdk.cpp_um, cfg.pdk.cell_width_um)      # the snapped pitches (PDK fall-back values)
    pitches = der.pitches
    out = {}
    for P in pitches:
        for w, l in bt.slit_sizes(cfg):
            t = bt.make_template(cfg, 0, P, w, l)
            sl = t.slit
            c = slit_cell(sl.depth, P, row, sl.w_mean, sl.l_mean, sl.liner, sl.barrier, nt.k_fill(cfg, sl), K["si_thin"],
                          h=h, stagger=t.stagger)
            out[t.name] = dict(t_um=sl.depth, **{k: float(v) for k, v in c.items() if k != "t"})
    return out


def bsm_stack(itf, col_pitch):
    """BM1 straps (along y, Vdd + Vss per nTSV column), BM2/BM3 (no routing used by the design: dielectric + via pads),
    BM4 grid (along x, 1.44 um at 12.6 um) and BRDL (along y, 3.2 um at 12.6 um), vias BV1-BV4 at the strap crossings."""
    lay = {n: p for kind, n, p in itf}
    gp = 12.6
    lv = []
    # BM1 level: BM1_diel (SiO2) holds BV0 below (nTSV landing, counted in the nTSV cell) and BM1
    t1 = lay["BM1_diel"]["THICKNESS"]
    f1 = 2 * 0.224 / col_pitch
    # 4 via stacks per same-net crossing of a BM1 strap and a BM4 strap: crossings per um2 = 1 / (col_pitch * gp)
    def fvia(area):
        return 4 * area / (col_pitch * gp)
    def kv(name, tv):
        v = next(p for kind, n, p in itf if n == name)
        return k_wf(v["RPV"] * v["AREA"] * 1e-12 / (tv * 1e-6)), v["AREA"]
    tc = lay["BM1"]["THICKNESS"]
    kvia, av = kv("BV1", lay["BM2_diel"]["THICKNESS"] - lay["BM2"]["THICKNESS"])
    lv.append(dict(name="BM1", **line_via_cell(tc, t1 - tc, 0.224, f1, k_wf(lay["BM1"]["RPSQ"] * tc * 1e-6), K["sio2"], K["sio2"],
                                               along="y")))
    for nm, via in (("BM2", "BV2"), ("BM3", "BV3")):
        tc = lay[nm]["THICKNESS"]; td = lay[nm + "_diel"]["THICKNESS"]
        kvia, av = kv(via, td - tc)
        lv.append(dict(name=nm, **line_via_cell(tc, td - tc, 0.36, 0.05, k_wf(lay[nm]["RPSQ"] * tc * 1e-6), K["lowk"], K["lowk"],
                                                av, fvia(av), kvia, along="x")))       # landing pads only (5 %, est.)
    tc = lay["BM4"]["THICKNESS"]; td = lay["BM4_diel"]["THICKNESS"]
    kvia, av = kv("BV4", td - tc)
    lv.append(dict(name="BM4", **line_via_cell(tc, td - tc, 1.44, 1.44 / gp, k_wf(lay["BM4"]["RPSQ"] * tc * 1e-6), K["lowk"], K["lowk"],
                                               av, min(16 * av / (2 * gp * gp), 0.5), kvia, along="x")))
    tc = lay["BRDL"]["THICKNESS"]; td = lay["BRDL_diel"]["THICKNESS"]
    lv.append(dict(name="BRDL", **line_via_cell(tc, td - tc, 3.2, 3.2 / gp, k_wf(lay["BRDL"]["RPSQ"] * tc * 1e-6), K["lowk"], K["lowk"],
                                                along="y")))
    return lv


def main():
    t0 = time.time()
    itf = read_itf(find_itf())
    res = {}
    beol = front_beol(itf); print("beol", time.time() - t0, flush=True)
    res["logic_beol"] = dict(**combine(beol), levels=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in l.items()} for l in beol],
                             source="GT2N ITF M0-M13+RDL; density 40 %, via use 10 % (est.); WF metal k; low-k 0.3 (est.)")
    res["memory_beol"] = dict(res["logic_beol"], source="assumed = logic BEOL (est.)")
    fe, kfe = feol_cell(itf, True)
    res["feol_bpr"] = dict(t_um=fe["t"], **{k: float(v) for k, v in fe.items() if k != "t"}, source="GT2N ITF BPR/BOX/GATE/SDCON; nand2_x1 footprint")
    print("feol", time.time() - t0, flush=True)
    fm, kfm = feol_cell(itf, False)
    res["memory_feol"] = dict(t_um=fm["t"], **{k: float(v) for k, v in fm.items() if k != "t"}, source="device level + BOX, no BPR (est.)")
    # thinned Si + slit nTSV, one per template (pitch x slit size); row height 0.144 um, one slit per rail per column
    res["tsi_ntsv"] = tsi_ntsv_table()
    res["bsm"] = {}
    for P in (12.6, 25.2, 50.4):
        lv = bsm_stack(itf, P)
        res["bsm"][f"P{P:.2f}"] = dict(**combine(lv), levels=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in l.items()} for l in lv])
    hb = pillar_cell(1.0, 1.0, 1.0, 0.25, 0.0, 0.0, K["cu_bulk"], K["sio2"], h=0.02)
    res["hybrid_bond"] = dict(t_um=1.0, **{k: float(v) for k, v in hb.items() if k != "t"}, source="Cu pads d = 0.5 um at 1 um pitch in SiO2 (est.)")
    ub = pillar_cell(15.0, 50.0, 50.0, 12.5, 0.0, 0.0, K["ub"], K["uf"], h=1.0)
    res["ubump"] = dict(t_um=15.0, **{k: float(v) for k, v in ub.items() if k != "t"}, source="d = 25 um (est.) at 50 um pitch [cfg]; bump 60, UF 4.3 [SH]")
    c4 = pillar_cell(50.0, 150.0, 150.0, 37.5, 0.0, 0.0, K["ub"], K["uf"], h=3.0)
    res["c4"] = dict(t_um=50.0, **{k: float(v) for k, v in c4.items() if k != "t"}, source="d = 75 um at 150 um pitch (est.); C4 60, UF 4.3 [SH]")
    res["_materials"] = dict(k=K, src=SRC, F_LINE=F_LINE, VIA_USE=VIA_USE, runtime_s=time.time() - t0)
    json.dump(res, open(os.path.join(HERE, "out", "keff.json"), "w"), indent=1, default=float)
    np.save(os.path.join(HERE, "out", "feol_cell_k.npy"), kfe)
    for nm in ("logic_beol", "feol_bpr", "memory_feol", "hybrid_bond", "ubump", "c4"):
        r = res[nm]; print(f"{nm:12s} t={r['t_um']:.3f} um  kz={r['kz']:.3f}  kxy={r['kxy']:.2f}")
    for nm, r in res["tsi_ntsv"].items():
        print(f"tsi {nm:12s} kz={r['kz']:.2f} (mix {r['kz_rule_of_mixtures']:.2f}) kxy={r['kxy']:.2f}")
    for nm, r in res["bsm"].items():
        print(f"bsm {nm} t={r['t_um']:.3f} kz={r['kz']:.3f} kxy={r['kxy']:.2f}")
    print(f"{time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    main()
