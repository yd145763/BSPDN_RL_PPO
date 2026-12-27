"""bspdn_coupled - one electro-thermal loop over the existing electrical (../bspdn_tiles) and thermal (../bspdn_thermal) code.

    layout + nTSV template per tile  ->  static IR drop and power per thermal layer (I^2 R of every PDN element)
    ->  effective k of the thinned Si + nTSV and of the BSM, per template (voxel unit cells)
    ->  package thermal solve: compact RC (seconds) or FEM (scikit-fem, AMG-CG, ~1 min / 3 GB per case)
    ->  feedback: R(T) = R0 (1 + beta (T - T0)) on every metal, leakage(T) (Lim 2013), re-solve the IR drop, iterate.

Nothing in the two existing folders is changed: their modules are imported, and the few pieces that were hard-wired there
(the greedy-repair assignment in power.py, one P12.60 keff for every tile in fem_package.py, /tmp paths, LU only) are
re-done here as functions that take the assignment and the keff table as arguments.
All paths are relative to this file, so the folder works from any drive (Windows included).
"""
from __future__ import annotations
import os, sys, json, time, copy, zipfile, contextlib, gc
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TILES = os.path.join(ROOT, "bspdn_tiles")
THERMAL = os.path.join(ROOT, "bspdn_thermal")
HIER = os.path.join(ROOT, "bspdn_hier")
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figs")
for _p in (TILES, THERMAL, HIER):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm
from bspdn_tiles import domain as bd, evaluate as be
from bspdn_tiles.geometry import NETS
import stack as st, keff as kf, rc_model as rc, fem_package as fp, electrothermal as et
import power as pw                                     # bspdn_thermal/power.py: full_network()

T0 = et.T0                                             # 25 C, reference of every R and of the PDK leakage
BETA = et.BETA                                         # 0.0039 /K, Todri-Sanial & Tan Eq. 8.8
ROLES = ("feol", "tsi", "bsm", "ubump", "substrate")
NT = fp.NT


# =====================================================================================================================
# 1. electrical set-up
# =====================================================================================================================
class Ctx:
    """Everything the electrical side needs, built once: config, PDK, grid, templates, geometries, reduced tile models,
    power map and evaluator.  `overrides` are config.toml keys, e.g. {"ntsv.pitches_um": [6.3, 12.5]}."""

    def __init__(self, overrides=None, verbose=True):
        t0 = time.time()
        self.cfg = bc.load_config(os.path.join(TILES, "config.toml"), **(overrides or {}))
        self.pdk = bp.load_pdk(self.cfg, verbose=verbose)
        self.der = bc.check_grid(self.cfg, self.pdk.row_h, self.pdk.cpp, self.pdk.cell_w)
        self.tmpls = bt.make_templates(self.cfg, self.pdk, self.der)
        self.names = [t.name for t in self.tmpls]
        self.geoms = [bg.build_geometry(self.der, t, self.cfg) for t in self.tmpls]
        self.models = [tn.characterize(g, self.cfg, self.pdk) for g in self.geoms]
        self.P = pm.load_power_map(self.cfg, self.der)
        self.ev = be.Evaluator(self.cfg, self.pdk, self.der, self.tmpls, self.models, self.P)
        self._full = {}
        self.t_setup = time.time() - t0
        if verbose:
            print(f"{len(self.tmpls)} templates characterized in {self.t_setup:.0f} s: {', '.join(self.names)}")

    def index(self, name):
        return self.names.index(name)

    def full_network(self, a):
        if a not in self._full:
            self._full[a] = pw.full_network(self.geoms[a], self.cfg, self.pdk)
        return self._full[a]


def design_assignment(ctx, source="summary"):
    """The chip design.  'summary': the dynamic greedy-repair assignment saved by bspdn_tiles_workflow.ipynb
    (out/summary.json); 'greedy': re-run greedy repair here (static + dynamic budget, ~1 min)."""
    if source == "summary":
        s = json.load(open(os.path.join(TILES, "out", "summary.json")))
        A = np.array(s["greedy_repair_dynamic"]["assignment"], int)
        names = [t["name"] for t in s["templates"]]
        if all(n in ctx.names for n in names):
            return np.vectorize(lambda a: ctx.index(names[a]))(A)      # the saved indices refer to the saved template list
        # saved with other templates (e.g. the earlier round nTSVs): keep each tile's pitch and its size rank (small /
        # large), so the design is the same chip with the nTSVs swapped
        saved = s["templates"]
        def same_slot(a):
            p = saved[a]["pitch_um"]
            same_p = [k for k, q in enumerate(saved) if abs(q["pitch_um"] - p) < 1e-9]
            rank = same_p.index(a)
            mine = [t for t in ctx.tmpls if abs(t.pitch - p) < 1e-9]
            return mine[min(rank, len(mine) - 1)].idx
        print("design: the saved assignment uses other templates (" + ", ".join(sorted(set(names[a] for a in A.ravel())))
              + "); mapped to the same pitch and size rank: "
              + ", ".join(f"{names[a]} -> {ctx.names[same_slot(a)]}" for a in sorted(set(A.ravel().tolist()))))
        return np.vectorize(same_slot)(A)
    A0, _ = be.greedy_repair(ctx.ev)
    A, _ = be.greedy_repair(ctx.ev, start=A0, dynamic=True)
    return A


def electrical(ctx, A, P_map=None):
    """Static IR drop and every heat source of the PDN for assignment A and tile power P_map (W, default the power map).
    Generalises bspdn_thermal/power.py (which is fixed to the saved greedy-repair design).  Returns a dict with per-tile
    (n, n) arrays: cells, leak, vbpr, rail, ntsv, bsm, via_bsm_grid, grid, bump_tile; loss_pkg (W); static_worst /
    static_mean (mV); ncell; and the totals."""
    cfg, pdk = ctx.cfg, ctx.pdk
    A = np.asarray(A, int)
    P_map = ctx.P if P_map is None else np.asarray(P_map, float)
    D = bd.Domain(cfg, ctx.der, ctx.models, A, P_map)
    res = D.static()
    ic = res.i_cell
    n = A.shape[0]
    comp = {k: np.zeros((n, n)) for k in ("cells", "leak", "vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid")}
    ncell = np.zeros((n, n), int)
    for (i, j) in D.tile_idx:
        a = A[i, j]
        tm, NF = ctx.models[a], ctx.full_network(a)
        I = ic[i, j]; ncell[i, j] = tm.n_cells
        vp = res.vp[(i, j)]
        p_in = 0.0
        for net in NETS:
            f = NF[net]
            v = np.zeros(f["N"])
            v[f["pidx"]] = vp[net]
            v[f["iidx"]] = f["lu"].solve(f["b"][f["iidx"]] * I - f["Gip"] @ vp[net])
            dv = v[f["ea"]] - v[f["eb"]]
            loss = dv ** 2 / f["eR"]
            for k in ("ntsv", "bsm", "via_bsm_grid", "grid"):
                comp[k][i, j] += loss[f["kind"] == k].sum()
            t = f["kind"] == "ntsv"
            ea, eb = f["ea"][t], f["eb"][t]
            tap_is_a = f["is_tap"][ea]
            vt = np.where(tap_is_a, v[ea], v[eb]); vo = np.where(tap_is_a, v[eb], v[ea])
            p_in += (vt * (vo - vt) / f["eR"][t]).sum()
        vc = tm.cell_voltages(vp, I)
        comp["cells"][i, j] = I * vc.sum()
        comp["vbpr"][i, j] = tm.n_cells * 2 * pdk.r_vbpr * I ** 2
        comp["rail"][i, j] = p_in - comp["cells"][i, j] - comp["vbpr"][i, j]
        comp["leak"][i, j] = tm.n_cells * pdk.i_leak * vc.mean()
    m = D._mna(); m.add_i_vec(D._load_vectors(ic))
    _, ib_all = m.dc()
    nb = len(D.bumps)
    loss_bump = np.abs(ib_all[:nb]) ** 2 * cfg.package.r_bump
    loss_pkg = float((np.abs(ib_all[nb:nb + 2]) ** 2 * cfg.package.r_pkg).sum())
    bump_tile = np.zeros((n, n))
    owner = {}
    for (i, j), d in D.tile_idx.items():
        for net in NETS:
            for k in d[net]:
                owner.setdefault(int(k), (i, j))
    for q, (kb, _) in enumerate(D.bumps):
        if int(kb) in owner:
            bump_tile[owner[int(kb)]] += loss_bump[q]
    on_die = sum(comp[k] for k in ("vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid"))
    supply = cfg.pdk.vdd * (ic * ncell).sum()
    out = dict(comp, bump_tile=bump_tile, loss_pkg=loss_pkg, ncell=ncell, i_cell=ic, A=A, P_map=P_map,
               static_worst=res.static_worst, static_mean=res.static_mean, pdn_tile=on_die)
    out["ntsv_count"] = float(ctx.ev.ntsv[A].sum())
    out.update(P_cells_W=float(comp["cells"].sum()), P_leak_W=float(comp["leak"].sum()),
               loss_on_die_mW=float(on_die.sum() * 1e3), loss_bumps_mW=float(loss_bump.sum() * 1e3),
               loss_pkg_mW=loss_pkg * 1e3, P_supply_W=float(supply),
               energy_check_mW=float((supply - comp["cells"].sum() - on_die.sum() - loss_bump.sum() - loss_pkg) * 1e3),
               worst_static_mV=float(res.static_worst.max()), ntsv_I2R_mW=float(comp["ntsv"].sum() * 1e3))
    return out


def sources(E, Tl=None, beta=BETA):
    """Heat per tile and thermal layer.  Tl[role] = layer temperature per tile (C) scales every metal loss by
    R(T)/R0 at fixed current (the current change from leakage is already in E, which was solved at the hot P map)."""
    s = (lambda r: 1.0) if Tl is None else (lambda r: 1 + beta * (Tl[r] - T0))
    return dict(feol=E["cells"] + (E["vbpr"] + E["rail"]) * s("feol"), tsi=E["ntsv"] * s("tsi"),
                bsm=(E["bsm"] + E["via_bsm_grid"] + E["grid"]) * s("bsm"), ubump=E["bump_tile"] * s("ubump"),
                substrate=np.full_like(E["cells"], E["loss_pkg"] / E["cells"].size) * s("substrate"))


def operating_power(E, Tl=None, beta=BETA):
    """Copy of an electrical() result with every metal loss scaled to its R(T) at the layer temperatures Tl, so that
    sources(operating_power(E, Tl)) == sources(E, Tl) (the package-plane loss, < 0.1 mW, is spread with the die-mean R(T)).  The zoom sub-models read the per-element losses from it."""
    O = dict(E)
    if Tl is None:
        return O
    s = lambda r: 1 + beta * (Tl[r] - T0)
    for k, r in (("vbpr", "feol"), ("rail", "feol"), ("ntsv", "tsi"), ("bsm", "bsm"), ("via_bsm_grid", "bsm"), ("grid", "bsm"),
                 ("bump_tile", "ubump")):
        O[k] = E[k] * s(r)
    O["loss_pkg"] = E["loss_pkg"] * float(np.mean(s("substrate")))
    O["static_worst"] = E["static_worst"] * s("feol")
    return O


# =====================================================================================================================
# 2. effective conductivities per template (thinned Si + nTSV, BSM)
# =====================================================================================================================
def itf_path(cfg):
    """GT2N ITF, extracted next to config.toml (cfg.pdk.extract_to, default bspdn_tiles/_pdk), never to a fixed path."""
    rel = "GAA_PDK/GT2N/nxtgrd/GT2.itf"
    dst = os.path.join(cfg._dir, cfg.pdk.extract_to)
    p = os.path.join(dst, *rel.split("/"))
    if not os.path.exists(p):
        with zipfile.ZipFile(os.path.join(cfg._dir, cfg.pdk.zip_path)) as z:
            z.extract(rel, dst)
    return p


def ntsv_cell(cfg, row_h, pitch, slit, stagger, h=0.005):
    """Thinned Si + slit nTSV unit cell with the real template geometry: pitch (x) x 2 rows (y), the Vdd slit on one rail
    at x_c - s/2 and the Vss slit on the next rail at x_c + s/2 (periodic images included), each slit the mean Mo
    cross-section w_mean x l_mean (long axis along the rail), barrier, SiO2 liner (bspdn_tiles/ntsv.py, keff.slit_cell)."""
    from bspdn_tiles import ntsv as nt
    c = kf.slit_cell(slit.depth, pitch, row_h, slit.w_mean, slit.l_mean, slit.liner, slit.barrier, nt.k_fill(cfg, slit),
                     kf.K["si_thin"], h=h, stagger=stagger)
    return dict(t_um=slit.depth, kz=float(c["kz"]), kx=float(c["kx"]), ky=float(c["ky"]), kxy=float(c["kxy"]),
                f_fill=float(c["f_fill"]), f_cond=float(c["f_cond"]), k_fill=float(c["k_fill"]))


def bsm_keff(itf, col_pitch, cache):
    key = f"{col_pitch:.4f}"
    if key not in cache:
        c = kf.combine(kf.bsm_stack(itf, col_pitch))
        cache[key] = dict(t_um=c["t_um"], kz=c["kz"], kxy=c["kxy"])
    return cache[key]


def keff_table(ctx, recompute=False, verbose=True):
    """keff of the two template-dependent layers for every template of ctx.  The BSM unit cells take 15-45 s each and the
    slit unit cells a few s, so both are cached in out/keff_templates.json (BSM per nTSV pitch, Si + nTSV per template
    and slit geometry)."""
    fn = os.path.join(OUT, "keff_templates.json")
    cache = {} if (recompute or not os.path.exists(fn)) else json.load(open(fn))
    bsm_c = cache.setdefault("bsm", {})
    itf = None
    tab = {}
    for t in ctx.tmpls:
        if f"{t.pitch:.4f}" not in bsm_c:
            itf = itf or kf.read_itf(itf_path(ctx.cfg))
            t0 = time.time()
            bsm_keff(itf, t.pitch, bsm_c)
            if verbose:
                print(f"  BSM unit cell, column pitch {t.pitch} um: {time.time() - t0:.0f} s", flush=True)
        tsi_c = cache.setdefault("tsi", {})
        key = f"{t.name}|{t.slit}|{ctx.cfg.ntsv.rho_bulk}|{ctx.cfg.ntsv.size_coeff}"
        if key not in tsi_c:
            tsi_c[key] = ntsv_cell(ctx.cfg, ctx.der.row_h, t.pitch, t.slit, t.stagger)
        tab[t.name] = dict(tsi=dict(tsi_c[key]), bsm=dict(bsm_c[f"{t.pitch:.4f}"]), pitch=t.pitch, width=t.width,
                           length=t.length)
    json.dump(cache, open(fn, "w"), indent=1)
    return tab


def with_thermal_vias(tab, k_col=None):
    """What-if (not in the present PDN): every nTSV continues as a via stack of the same (slit) cross-section through the
    BSM (BM1-BRDL) to the global grid.  Parallel columns: kz_bsm' = kz_bsm (1 - f) + f k_col, f = the nTSV
    conductor area fraction.  k_col defaults to the Mo fill k of the nTSV (the BEOL vias are similar or better)."""
    out = copy.deepcopy(tab)
    for nm, d in out.items():
        f = d["tsi"]["f_fill"]
        kc = d["tsi"]["k_fill"] if k_col is None else k_col
        d["bsm"]["kz"] = d["bsm"]["kz"] * (1 - f) + f * kc
        d["bsm"]["what_if"] = "thermal via stack under every nTSV"
    return out


@contextlib.contextmanager
def patched_stack(tsi=None, bsm=None, r_ext=None):
    """Make stack.build() (used by rc_model and fem_package) return the given tsi / bsm keff and board R_ext."""
    orig_load, orig_rext = st.load_keff, st.R_EXT
    base = orig_load()
    def load():
        ke = copy.deepcopy(base)
        if tsi is not None:
            ke["tsi_ntsv"]["P12.60_w40L420"] = dict(ke["tsi_ntsv"]["P12.60_w40L420"], kz=tsi["kz"], kxy=tsi["kxy"],
                                                    t_um=tsi.get("t_um", ke["tsi_ntsv"]["P12.60_w40L420"]["t_um"]))
        if bsm is not None:
            ke["bsm"]["P12.60"] = dict(ke["bsm"]["P12.60"], kz=bsm["kz"], kxy=bsm["kxy"], t_um=bsm.get("t_um", ke["bsm"]["P12.60"]["t_um"]))
        return ke
    st.load_keff = load
    if r_ext is not None:
        st.R_EXT = r_ext
    try:
        yield
    finally:
        st.load_keff, st.R_EXT = orig_load, orig_rext


def mean_keff(tab, names, A):
    """Die-average keff of an assignment for the one-node RC model.  The tiles sit side by side and carry the vertical
    flux in parallel, so the area (arithmetic) mean of kz is the right average for 1-D vertical flow."""
    out = {}
    for lay in ("tsi", "bsm"):
        kz = np.array([[tab[names[a]][lay]["kz"] for a in row] for row in A])
        kxy = np.array([[tab[names[a]][lay]["kxy"] for a in row] for row in A])
        out[lay] = dict(kz=float(kz.mean()), kxy=float(kxy.mean()), t_um=tab[names[A[0, 0]]][lay]["t_um"])
    return out


# =====================================================================================================================
# 3. thermal solvers with one interface: solve(src) -> dict(T_feol_mean, T_feol_max, Tl{role: (n, n)}, flows)
# =====================================================================================================================
BOARDS = {"h10": dict(board="h10", r_ext=None), "rext20": dict(board="rext20", r_ext=20.0),
          "rext1": dict(board="rext20", r_ext=1.0)}           # rext1: what-if, cold plate under the board (dual-sided)


class RCThermal:
    """Compact network of rc_model.py (lid feet / air gap as a third path), with the die-average keff of the assignment.
    One node for the die: every tile gets the die-mean FEOL temperature."""
    kind = "RC"

    def __init__(self, variant, board, keff=None):
        self.variant, self.board = variant, board
        self.keff = keff
        b = BOARDS[board]
        self._b, self._rext = b["board"], b["r_ext"]

    def solve(self, src):
        P = float(sum(v.sum() for v in src.values()))
        with patched_stack(**(self.keff or {}), r_ext=self._rext):
            r = rc.model(self.variant, self._b, "itf", P=P)
        T = r["T_feol_mean_C"]
        Tl = {k: np.full((NT, NT), T) for k in ROLES}
        return dict(T_feol_mean=T, T_feol_max=T, Tl=Tl, P_W=P, up_fraction=r["up_fraction"], Q_W=r["Q_W"],
                    R_up=r["R_up"], R_down=r["R_down"], R_ja=r["R_ja"], rc=r)


class FEMThermal(fp.Package):
    """The package FEM of fem_package.py with three changes: (a) the thinned-Si and BSM keff of every tile's own template
    (fem_package uses the P12.60 values everywhere), (b) AMG-CG instead of LU (the LU of the 109k-node lidded mesh takes
    ~4.5 min and ~8 GB; AMG ~25 s and ~3 GB, same temperatures to 1 mK) and (c) warm starts for the electro-thermal
    iterations.  The mesh, materials and boundary conditions are those of fem_package.Package (same code)."""
    kind = "FEM"

    def __init__(self, variant, board, A=None, tab=None, names=None, per_tile=3, beol="itf", solver="amg"):
        t0 = time.time()
        b = BOARDS[board]
        self.variant, self.board = variant, board
        with patched_stack(r_ext=b["r_ext"]):
            self.L = st.build(variant, beol)
            D, I, S, G, K = st.DIE_HALF, st.INT_HALF, st.SUB_HALF, st.LEG_IN, st.SINK_HALF
            TILE = fp.TILE
            die = list(np.arange(NT + 1) * TILE - D)
            right = [560, 650, 780, I, 1200, 1400, G, 1800, S, 2300, 2600, K]
            bx = sorted([-v for v in right] + die + right)
            self.x = fp.lines(np.array(bx), [per_tile if (a >= -D - 1e-6 and c <= D + 1e-6) else 1 for a, c in zip(bx[:-1], bx[1:])])
            zb = [0.0] + [l["z1"] for l in self.L]
            self.z = fp.lines(np.array(zb), [l["n"] for l in self.L])
            self.fem = f = fp.TensorFEM(self.x, self.x, self.z)
            self.lay = np.searchsorted(np.array([l["z1"] for l in self.L]), f.zc)
            kz = np.zeros(f.nel); kxy = np.zeros(f.nel)
            inside = np.zeros(f.nel, bool)
            for i, l in enumerate(self.L):
                m = self.lay == i
                ins = m & (np.abs(f.xc) <= l["half"]) & (np.abs(f.yc) <= l["half"])
                kz[ins] = l["kz"]; kxy[ins] = l["kxy"]; inside |= ins
                kz[m & ~ins] = st.K_AIR; kxy[m & ~ins] = st.K_AIR
            if variant == "lidded":
                zl0 = next(l for l in self.L if l["name"] == "Cu lid")["z0"]
                z_c4 = next(l for l in self.L if l["name"].startswith("C4"))
                leg = st.lid_leg(f.xc, f.yc) & (f.zc > z_c4["z0"]) & (f.zc < zl0) & ~inside
                kz[leg] = 400; kxy[leg] = 400
                adh = leg & (f.zc < z_c4["z1"])
                kz[adh] = st.K_ADH; kxy[adh] = st.K_ADH
            self.ti = np.floor((f.yc + D) / TILE).astype(int)
            self.tj = np.floor((f.xc + D) / TILE).astype(int)
            self.in_die = (np.abs(f.xc) < D) & (np.abs(f.yc) < D)
            if A is not None and tab is not None:                       # (a) per-tile keff of the two template layers
                A = np.asarray(A, int)
                ti, tj = np.clip(self.ti, 0, NT - 1), np.clip(self.tj, 0, NT - 1)
                for role in ("tsi", "bsm"):
                    m = (self.lay == self.role_layer(role)) & self.in_die
                    KZ = np.array([[tab[names[a]][role]["kz"] for a in row] for row in A])
                    KX = np.array([[tab[names[a]][role]["kxy"] for a in row] for row in A])
                    kz[m] = KZ[ti[m], tj[m]]; kxy[m] = KX[ti[m], tj[m]]
            self.kz, self.kxy = kz, kxy
            f.assemble(kxy, kz)
            ztop = self.z[-1]
            self.h_top = 1.0 / (st.R_CA * (2 * st.SINK_HALF * fp.UM) ** 2)
            self.i_top = f.add_robin(f.facets_where(lambda x, y, z: np.isclose(z, ztop)), self.h_top, st.T_AMB)
            self.h_bot = st.H_BOARD if b["board"] == "h10" else 1.0 / (st.R_EXT * (2 * st.SUB_HALF * fp.UM) ** 2)
            self.i_bot = f.add_robin(f.facets_where(lambda x, y, z: np.isclose(z, 0.0) & (np.abs(x) <= S + 1e-6) & (np.abs(y) <= S + 1e-6)),
                                     self.h_bot, st.T_AMB)
            f.factor(method=solver)                                     # (b)
        self._x = None
        self.t_setup = time.time() - t0

    def solve(self, src, tol=1e-10):
        f = self.fem
        q = self.q_field(src)
        P_in = float((q * f.vol).sum())
        rhs = f.load(q) + f.hb
        if getattr(f, "_amg", False):
            x0 = None if self._x is None else self._x / f._d               # (c)
            res = []
            y = f._ml.solve(f._d * rhs, x0=x0, tol=tol, accel="cg", maxiter=3000, residuals=res)
            T = f._d * y
            self.iters = len(res)
        else:
            T = f._lu.solve(rhs)
        self._x = T
        up = f.robin_flux(T, self.i_top); down = f.robin_flux(T, self.i_bot)
        Tl = {r: self.tile_T(T, r) for r in ROLES}
        feol = self.lay == self.role_layer("feol")
        self.T = T
        return dict(T_feol_mean=float(Tl["feol"].mean()), T_feol_max=float(T[f.mesh.t[:, feol]].max()), Tl=Tl, P_W=P_in,
                    up_fraction=up / P_in, Q_W=dict(sink=up, board=down), energy_balance_W=P_in - up - down, T=T)


def fem(variant, board, A=None, tab=None, names=None, **kw):
    return FEMThermal(variant, board, A, tab, names, **kw)


# =====================================================================================================================
# 4. electro-thermal loop (temperature -> R(T), leakage(T) -> IR drop and power -> temperature)
# =====================================================================================================================
def electrothermal(ctx, A, thermal, n_iter=2, beta=BETA, E0=None, verbose=True, on_solve=None):
    """Iterate T -> (leakage, R) -> IR drop + PDN loss -> T.  Leakage changes the tile current, so the IR drop is
    re-solved at the hot power map; R(T) scales every drop and every metal loss of a tile by 1 + beta (T_tile - T0)
    (exact when the whole die is at one temperature; the die spans ~4-5 K here, so the error is ~0.1 % of the drop).
    Iteration 0 is the electrical solution at 25 C; iterations 1..n_iter are the feedback loops.
    on_solve(k, thermal, E_op, src, Tl_used) is called after every thermal solve (k = iteration); E_op is E with every metal
    loss at its R(T) (operating_power), which is what the zoom sub-models need."""
    E0 = E0 or electrical(ctx, A)
    leak0 = E0["leak"]
    Tl = {r: np.full(A.shape, T0) for r in ROLES}
    hist = []
    E = E0
    for k in range(n_iter + 1):
        if k:
            P_map = ctx.P + leak0 * (et.leak_factor(Tl["feol"]) - 1)
            E = electrical(ctx, A, P_map)
        src = sources(E, Tl if k else None, beta)
        s_feol = 1 + beta * (Tl["feol"] - T0)
        drop = E["static_worst"] * s_feol
        r = thermal.solve(src)
        if on_solve is not None:
            on_solve(k, thermal, operating_power(E, Tl if k else None, beta), src, Tl)
        pdn = float(((E["vbpr"] + E["rail"]) * s_feol + E["ntsv"] * (1 + beta * (Tl["tsi"] - T0)) +
                     (E["bsm"] + E["via_bsm_grid"] + E["grid"]) * (1 + beta * (Tl["bsm"] - T0))).sum())
        hist.append(dict(iteration=k, P_total_W=r["P_W"], leakage_W=float((leak0 * et.leak_factor(Tl["feol"])).sum()),
                         pdn_on_die_mW=pdn * 1e3, worst_IR_mV=float(drop.max()), mean_IR_mV=float((E["static_mean"] * s_feol).mean()),
                         T_feol_max_C=r["T_feol_max"], T_feol_mean_C=r["T_feol_mean"], drop=drop, Tl_feol=r["Tl"]["feol"],
                         Tl_used_feol=Tl["feol"].copy()))
        if verbose:
            h = hist[-1]
            print(f"  it {k}: P {h['P_total_W'] * 1e3:7.2f} mW  leak {h['leakage_W'] * 1e3:6.2f} mW  PDN {h['pdn_on_die_mW']:6.3f} mW  "
                  f"worst IR {h['worst_IR_mV']:6.3f} mV  FEOL max {h['T_feol_max_C']:6.2f} C  mean {h['T_feol_mean_C']:6.2f} C", flush=True)
        Tl_used = Tl if k else None
        Tl = r["Tl"]
    Rt = (hist[0]["T_feol_max_C"] - st.T_AMB) / hist[0]["P_total_W"]
    dPdT = (hist[1]["P_total_W"] - hist[0]["P_total_W"]) / max(hist[0]["T_feol_max_C"] - T0, 1e-9)
    return dict(history=hist, loop_gain=Rt * dPdT, runaway=bool(Rt * dPdT >= 1),
                converged_dT_last_K=abs(hist[-1]["T_feol_max_C"] - hist[-2]["T_feol_max_C"]), E_hot=E,
                E_op=operating_power(E, Tl_used, beta), Tl_final=Tl)


# =====================================================================================================================
# 4b. top-down zoom: package -> tile -> region -> cell (global-local sub-models of bspdn_thermal/submodel.py)
# =====================================================================================================================
import submodel as sm                                  # bspdn_thermal/submodel.py (Lau & Chiang 2026, Sec. 8.6.2.1)
from types import SimpleNamespace

TILE_ROWS = 700                                        # standard-cell rows per 100.8 um tile


def snapshot(pk, E_op, src, A, tab=None, names=None, label=""):
    """What the zoom needs from one package FEM solution, without the 3 GB solver: the layer stack, the node lines, the
    temperature grid, and the electrical result (E_op, every loss at its R(T)) and heat sources that produced it."""
    return SimpleNamespace(L=copy.deepcopy(pk.L), x=np.array(pk.x), z=np.array(pk.z), G=pk.fem.grid(pk.T),
                           T_tile=pk.tile_T(pk.T, "feol"), variant=pk.variant, board=pk.board,
                           E=E_op, src={k: np.array(v) for k, v in src.items()}, A=np.asarray(A, int), label=label)


def zoom_spots(T_tile):
    """hottest tile; typical = inner tile closest to the median; edge = hottest tile on the die edge (as run_submodels)."""
    n = T_tile.shape[0]
    hot = tuple(int(v) for v in np.unravel_index(np.argmax(T_tile), T_tile.shape))
    med = np.median(T_tile)
    inner = [(i, j) for i in range(1, n - 1) for j in range(1, n - 1)]
    typ = min(inner, key=lambda ij: abs(T_tile[ij] - med))
    edge = [(i, j) for i in range(n) for j in range(n) if i in (0, n - 1) or j in (0, n - 1)]
    edg = max(edge, key=lambda ij: T_tile[ij])
    return dict(hottest=hot, typical=typ, edge=edg)


def _parent_for_tile(snap, name, tab):
    """The package layer stack with the thinned Si and BSM k of the zoomed tile's own template (stack.build puts the
    P12.60 values there); used for the homogenised layers of the tile sub-model."""
    P = SimpleNamespace(L=copy.deepcopy(snap.L), x=snap.x, z=snap.z, G=snap.G)
    if tab is not None:
        for l in P.L:
            if l.get("role") in ("tsi", "bsm"):
                d = tab[name][l["role"]]
                l["kz"], l["kxy"] = d["kz"], d["kxy"]
    return P


def _keff_for_pitch(name):
    """keff.json with the BSM level stack of the template's column pitch under the key region_level reads (P12.60)."""
    ke = copy.deepcopy(st.load_keff())
    pk_ = name.split("_")[0]
    if pk_ in ke["bsm"]:
        ke["bsm"]["P12.60"] = ke["bsm"][pk_]
    return ke


def _grid_view(loc):
    return SimpleNamespace(x=np.array(loc.x), y=np.array(loc.y), z=np.array(loc.z), G=np.array(loc.G))


def zoom(ctx, snap, tile, tab=None, levels=("tile", "region", "cell"), checks=False, heatmaps=None, verbose=True):
    """Global -> tile -> region -> cell at one tile of a package FEM snapshot.  Each level is a finer local model whose
    six faces take the parent's temperature (Dirichlet), and whose sources are the electrical losses of snap.E.
      tile   : 100.8 um tile + 50 um halo, homogenised layers, cell power at region resolution for the worst-IR tile
               (bspdn_tiles/out/heatmaps.npz) and uniform elsewhere;
      region : the region between the two nTSV columns around the tile's hot spot x 16 rows, PDN metal explicit;
      cell   : 3 x 3 nand2_x1 cells around the region's hot spot, FEOL voxel geometry (6 nm).
    checks=True adds the cut-distance study of run_submodels (tile halo 0 / 25 / 50 um, region halo x1 / x1.5,
    cell box 3 x 3 / 5 x 3).  Returns a dict of summaries and, in "_views", the temperature grids for plotting."""
    t0 = time.time()
    tile = tuple(int(v) for v in tile)
    a = int(snap.A[tile]); name = ctx.names[a]
    E, src = snap.E, snap.src
    P = dict(E); P["A"] = snap.A
    par = _parent_for_tile(snap, name, tab)
    H = heatmaps
    if H is None:
        fn = os.path.join(TILES, "out", "heatmaps.npz")
        H = dict(np.load(fn)) if os.path.exists(fn) else None
    preg = None
    if H is not None and tuple(int(v) for v in H["worst_tile"]) == tile:
        preg = (H["P_reg"], np.r_[0.0, H["tsv_x"], float(H["tile_um"])])
    g = ctx.geoms[a]; t = ctx.tmpls[a]
    geom = bt.thermal_geom(ctx.cfg, t, g)
    res = dict(case=snap.label, tile_ij=list(tile), template=name, region_power_map=preg is not None)
    views = {}
    say = (lambda *m: print(f"   [{snap.label} {tile}]", *m, flush=True)) if verbose else (lambda *m: None)
    # ---- tile ----
    halos = (0.0, 25.0, 50.0) if checks else (50.0,)
    res["tile_checks"] = []
    for h in halos:
        tloc, s_ = sm.tile_level(par, par.G, P, src, tile, h, preg)
        res["tile_checks"].append(s_)
    res["tile"] = s_
    views["tile"] = _grid_view(tloc)
    say(f"tile   max {s_['T_max_C']:.3f} C, mean {s_['T_mean_C']:.3f} C (package {s_['T_parent_mean_C']:.3f} C), "
        f"energy balance {s_['energy_balance_rel']:.1e}  ({time.time() - t0:.0f} s)")
    if "region" not in levels:
        res["_views"] = views
        return res
    # ---- region ----
    hx, hy = s_["hot_xy_um"]
    xc = np.array(geom["xc"])
    col = int(np.clip(np.searchsorted(xc, hx) - 1, 0, len(xc) - 2))
    row_c = int(np.clip(round(hy / sm.ROW), 16, TILE_ROWS - 16))
    preg_val = None
    if preg is not None:
        rows = slice(row_c - 8, row_c + 8)
        preg_val = np.nanmean(H["P_reg"][rows, col + 1]) * P["cells"][tile] / np.nansum(H["P_reg"]) / (12.6 * sm.ROW)
    ke = _keff_for_pitch(name)
    res["region_checks"] = []
    for hxl, hyl in (((1.26, 0.576), (1.89, 0.864)) if checks else ((1.26, 0.576),)):
        rloc, r_ = sm.region_level(par, tloc, P, src, tile, col, row_c, hxl, hyl, geom=geom, ke=ke, preg_val=preg_val)
        res["region_checks"].append(r_)
        if hxl == 1.26:
            reg_keep, res["region"] = rloc, r_
    r_ = res["region"]
    views["region"] = _grid_view(reg_keep)
    say(f"region device max {r_['T_device_max_C']:.3f} C, rail max {r_['T_rail_max_C']:.3f} C, "
        f"local - parent {r_['dT_local_max_minus_parent_max_mK']:+.1f} mK  ({time.time() - t0:.0f} s)")
    del tloc, rloc; gc.collect()
    if "cell" not in levels:
        res["_views"] = views
        return res
    # ---- cell ----
    cx, cy = r_["hot_xy_tile_um"]
    Pc = float(P["cells"][tile] / P["ncell"][tile])
    res["cell_checks"] = []
    for nx in ((3, 5) if checks else (3,)):
        cloc, c_ = sm.cell_level(par, reg_keep, P, tile, (cx, cy), n_x=nx, n_y=3, P_cell=Pc)
        res["cell_checks"].append(c_)
        if nx == 3:
            res["cell"] = c_
            views["cell"] = _grid_view(cloc)
        del cloc; gc.collect()
    c_ = res["cell"]
    say(f"cell   channel max {c_['T_channel_max_C']:.3f} C, self-heating {c_['self_heating_mK']:.1f} mK, "
        f"P_cell {c_['P_cell_nW']:.1f} nW  ({time.time() - t0:.0f} s)")
    res["t_s"] = time.time() - t0
    res["_views"] = views
    return res


def plot_zoom(res, snap, path=None, title=None):
    """Tile (logic FEOL), region (device level and thinned Si with the nTSVs) and cell (nanosheet level) temperature
    maps of one zoom result, in tile coordinates (um; the cell panel in nm from the cell box corner)."""
    import matplotlib.pyplot as plt
    V = res["_views"]
    fe = next(l for l in snap.L if l.get("role") == "feol"); ts = next(l for l in snap.L if l.get("role") == "tsi")
    i, j = res["tile_ij"]
    x0, y0 = j * sm.TILE - st.DIE_HALF, i * sm.TILE - st.DIE_HALF
    panels = [("tile", 0.5 * (fe["z0"] + fe["z1"]), "tile + halo, logic FEOL", x0, y0, 1.0)]
    if "region" in V:
        panels += [("region", fe["z1"] - 0.03, "region, device level", x0, y0, 1.0),
                   ("region", 0.5 * (ts["z0"] + ts["z1"]), "region, thinned Si + nTSV", x0, y0, 1.0)]
    if "cell" in V:
        panels += [("cell", fe["z0"] + 0.090 + 0.023 + 0.045, "3 x 3 cells, nanosheet level (nm)", V["cell"].x[0], V["cell"].y[0], 1e3)]
    widths = [1.0 if p[0] in ("tile", "cell") else 1.6 for p in panels]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * sum(widths), 3.4), gridspec_kw=dict(width_ratios=widths))
    axs = np.atleast_1d(axs)
    for ax, (lev, zq, tt, xo, yo, u) in zip(axs, panels):
        v = V[lev]
        k = int(np.argmin(np.abs(v.z - zq)))
        im = ax.pcolormesh((v.x - xo) * u, (v.y - yo) * u, v.G[:, :, k].T, shading="gouraud", cmap="inferno")
        ax.set_title(tt, fontsize=8, loc="left"); ax.grid(False)
        if lev == "tile":
            ax.set_aspect("equal"); ax.add_patch(plt.Rectangle((0, 0), sm.TILE, sm.TILE, fill=False, ec="cyan", lw=0.8, ls="--"))
        elif lev == "cell":
            ax.set_aspect("equal")
        else:
            ax.set_aspect("auto")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=7)
        cb.formatter.set_useOffset(False); cb.update_ticks()
        ax.tick_params(labelsize=7)
        ax.set_xlabel("x from the cell box corner (nm)" if lev == "cell" else "x in tile (µm)", fontsize=7)
    axs[0].set_ylabel("y in tile (µm)")
    fig.suptitle(title or f"{snap.label}: tile {tuple(res['tile_ij'])} ({res['template']}), temperature (°C)", fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def zoom_table(Z):
    """One row per zoom result: package tile mean, tile max, region device max, cell channel max (C)."""
    rows = []
    for key, r in Z.items():
        rows.append(dict(key=key, tile=tuple(r["tile_ij"]), template=r["template"], T_package_tile_mean=r["tile"]["T_parent_mean_C"],
                         T_tile_max=r["tile"]["T_max_C"], T_region_max=r.get("region", {}).get("T_device_max_C", np.nan),
                         T_rail_max=r.get("region", {}).get("T_rail_max_C", np.nan),
                         T_cell_max=r.get("cell", {}).get("T_channel_max_C", np.nan),
                         self_heating_mK=r.get("cell", {}).get("self_heating_mK", np.nan)))
    return rows


# =====================================================================================================================
# 5. capacitance / transients: thermal low-pass check
# =====================================================================================================================
RHO_C = dict(si=1.63e6, cu=3.45e6, al=2.42e6, oxide=1.6e6, lowk=1.4e6, tim=2.0e6, organic=2.0e6, ubump=2.0e6)   # J/m3K (est.)


def column_transient(variant="lidded", board="h10", q_flux=2.0e6, t_end=10.0, n_t=400):
    """1-D finite-volume column through the package stack under one tile (lateral spreading ignored -> the slowest,
    most conservative case), heated at the logic FEOL with a step q_flux (W/m2) at t = 0.  The two ends see the same
    1-D resistances to ambient as the compact model.  Returns (t, dT_feol(t), dT_steady, tau_63)."""
    L = st.build(variant, "itf")
    lab = {"Organic substrate": "organic", "Cu lid": "cu", "Heat-sink base (Al)": "al", "TIM1": "tim", "TIM2": "tim", "TIM": "tim",
           "C4 bumps + underfill": "ubump", "Micro-bumps + underfill": "ubump", "Si interposer (IVR)": "si", "Memory Si": "si",
           "Thinned Si + nTSV": "si"}
    z, k, c = [], [], []
    for l in L:
        n = max(4, int(np.ceil(np.log10(max(l["t"], 0.1)) * 6)))
        dz = l["t"] * 1e-6 / n
        for _ in range(n):
            z.append(dz); k.append(l["kz"]); c.append(RHO_C[lab.get(l["name"], "oxide" if "BEOL" in l["name"] or "FEOL" in l["name"] or "bond" in l["name"] or "metal" in l["name"] else "si")])
    z, k, c = map(np.array, (z, k, c))
    N = len(z)
    G = np.zeros((N, N))
    gi = 1.0 / (z[:-1] / (2 * k[:-1]) + z[1:] / (2 * k[1:]))
    for i in range(N - 1):
        G[i, i] += gi[i]; G[i + 1, i + 1] += gi[i]; G[i, i + 1] -= gi[i]; G[i + 1, i] -= gi[i]
    A_die = (2 * st.DIE_HALF * 1e-6) ** 2
    A_s = (2 * st.SINK_HALF * 1e-6) ** 2
    A_b = (2 * st.SUB_HALF * 1e-6) ** 2
    h_top = 1.0 / (st.R_CA * A_s) * A_s / A_die          # per die area: the whole R_ca acts on this column (conservative)
    h_bot = (st.H_BOARD if board == "h10" else 1.0 / (st.R_EXT * A_b)) * A_b / A_die
    G[-1, -1] += 1.0 / (z[-1] / (2 * k[-1]) + 1.0 / h_top)
    G[0, 0] += 1.0 / (z[0] / (2 * k[0]) + 1.0 / h_bot)
    zc = np.cumsum(z) - z / 2
    zf = next(l for l in L if l.get("role") == "feol")
    iq = np.where((zc >= zf["z0"] * 1e-6) & (zc <= zf["z1"] * 1e-6))[0]
    b = np.zeros(N); b[iq] = q_flux / len(iq)
    C = c * z
    Ts = np.linalg.solve(G, b)
    t = np.r_[0.0, np.logspace(-10, np.log10(t_end), n_t)]
    T = np.zeros(N); out = [0.0]
    import scipy.linalg as sla
    for a, bb in zip(t[:-1], t[1:]):
        dt = bb - a
        T = sla.solve(np.diag(C / dt) + G, C / dt * T + b, assume_a="sym")
        out.append(T[iq].mean())
    out = np.array(out)
    dTs = Ts[iq].mean()
    tau = float(np.interp(0.632 * dTs, out, t))
    return t, out, dTs, tau


def ripple_amplitude(q_ac, f, k=110.0, rho_c=RHO_C["si"]):
    """Peak temperature swing (K) of a surface heated with a sinusoidal flux of amplitude q_ac (W/m2) at frequency f,
    semi-infinite solid: dT = q_ac / (e sqrt(omega)), e = sqrt(k rho c) (thermal effusivity)."""
    return q_ac / (np.sqrt(k * rho_c) * np.sqrt(2 * np.pi * f))


def supply_power_vs_cap(ctx, A, scales=(1.0, 0.1, 0.01), t_stop=150e-9, avg_from=50e-9):
    """Load-step transient of the domain (bspdn_tiles Domain.dynamic) with the tile capacitance scaled by `scales`
    (1 = the total on-die capacitance: every paper-based C + the cells' C_int; 0.01 = 1 % of it).  Returns, per scale, the supply power
    averaged over [avg_from, t_stop], the worst dynamic drop, and the bound on the energy the capacitors can still hold
    back, C_tot * Vdd * worst drop.  The cells are current sources, so the on-die capacitance only moves charge in time: over any
    window that is long against the package ringing, the average power (= the heat) is the same."""
    out = []
    vdd = ctx.cfg.pdk.vdd
    for s in scales:
        models = []
        for m in ctx.models:
            mm = copy.copy(m); mm.c_tile = m.c_tile * s; models.append(mm)
        D = bd.Domain(ctx.cfg, ctx.der, models, A, ctx.P)
        r = D.dynamic(ctx.pdk, t_stop=t_stop)
        t = r.t
        w = t >= avg_from
        p = vdd * r.i_supply
        C = float(sum(models[a].c_tile for a in np.asarray(A).ravel()))
        out.append(dict(cap_scale=s, c_tile_total_nF=C * 1e9,
                        P_avg_W=float(np.trapezoid(p[w], t[w]) / (t[w][-1] - t[w][0])),
                        worst_dynamic_mV=float(r.dyn_worst.max()),
                        E_cap_bound_nJ=C * vdd * float(r.dyn_worst.max()) * 1e-3 * 1e9, t=t, p=p))
    return out


# =====================================================================================================================
# 6. sweeps
# =====================================================================================================================
def sweep(ctx, tab, cases=(("lidded", "h10"), ("lidded", "rext20"), ("lidless", "h10"), ("lidless", "rext20"), ("lidless", "rext1")),
          what_if_vias=True, verbose=True):
    """Uniform assignment of every template of ctx: IR drop, PDN loss, nTSV count, utilisation; then the RC temperature
    of every package case with that template's keff (and, optionally, with the thermal-via what-if)."""
    tab_v = with_thermal_vias(tab) if what_if_vias else None
    rows = []
    for a, t in enumerate(ctx.tmpls):
        t0 = time.time()
        A = be.uniform(ctx.ev, a)
        E = electrical(ctx, A)
        m = ctx.ev.evaluate(A)
        src = sources(E)
        row = dict(template=t.name, pitch_um=t.pitch, width_nm=t.width * 1e3, length_nm=t.length * 1e3, r_tsv_ohm=t.r_tsv, ntsv=E["ntsv_count"], ntsv_I2R_mW=E["ntsv_I2R_mW"], worst_IR_mV=E["worst_static_mV"],
                   mean_IR_mV=float(E["static_mean"].mean()), pdn_on_die_mW=E["loss_on_die_mW"],
                   P_total_mW=float(sum(v.sum() for v in src.values()) * 1e3), max_util=m["max_util"], feasible=m["feasible"],
                   kz_tsi=tab[t.name]["tsi"]["kz"], kz_bsm=tab[t.name]["bsm"]["kz"], f_fill=tab[t.name]["tsi"]["f_fill"],
                   warnings=bt.check_template(t, ctx.der, ctx.cfg))
        for v, b in cases:
            r = RCThermal(v, b, keff=dict(tsi=tab[t.name]["tsi"], bsm=tab[t.name]["bsm"])).solve(src)
            row[f"T_{v}_{b}"] = r["T_feol_mean"]; row[f"down_{v}_{b}"] = 1 - r["up_fraction"]
            if tab_v is not None:
                r2 = RCThermal(v, b, keff=dict(tsi=tab_v[t.name]["tsi"], bsm=tab_v[t.name]["bsm"])).solve(src)
                row[f"Tvia_{v}_{b}"] = r2["T_feol_mean"]
        rows.append(row)
        if verbose:
            print(f"  {t.name:12s} nTSV {row['ntsv']:9.0f}  worst IR {row['worst_IR_mV']:6.2f} mV  PDN {row['pdn_on_die_mW']:6.2f} mW  "
                  f"kz Si {row['kz_tsi']:5.1f} BSM {row['kz_bsm']:5.3f}  T lidded {row['T_lidded_h10']:6.3f}  lidless/20 {row['T_lidless_rext20']:6.3f} C"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
    return rows


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not (isinstance(v, np.ndarray) and v.size > 400)}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o
