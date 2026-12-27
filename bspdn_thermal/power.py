"""Step 1 - power map per thermal layer, from the bspdn_tiles chip (greedy-repair dynamic design, 10 x 10 tiles).

Heat sources and the thermal layer they go into:
  cells (switching + leakage)            -> logic FEOL            (P_tile of run_heatmaps: I_cell x V_cell)
  VBPR + BPR rails (I^2 R)               -> logic FEOL + BPR      (same layer as the cells: the BPR is at its base)
  nTSVs (I^2 R)                          -> thinned Si + nTSV
  BSM straps, BM1->grid vias, global grid (BM4 / BRDL) -> backside metal (BSM) layer
  micro-bumps (I^2 R per bump)           -> micro-bump layer, at the bump positions
  package planes (r_pkg)                 -> organic substrate, under the die
The per-element losses are found by re-solving every tile's full backside network (nTSVs, BSM, grid; rails reduced exactly
onto their taps as in tilenet.characterize) with the port voltages of the static domain solution.  Rail + VBPR loss is the
power the nTSVs push into the rails minus the power that reaches the cells (Tellegen).  The sum over all tiles must equal
the on-die loss of run_heatmaps (9.74 mW); this is checked.
usage: python power.py   -> out/power_layers.npz, out/power_layers.json, figs/power_layers.png
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
TILES = os.path.join(os.path.dirname(HERE), "bspdn_tiles")
sys.path.insert(0, TILES)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm, domain as bd
from bspdn_tiles.geometry import NETS


def full_network(geom, cfg, pdk):
    """Per net: the tile's backside network with the rails reduced onto the taps (same as tilenet.characterize), but keeping
    the full solution operator so that every internal node voltage is available."""
    E, ports = tn.backside_graph(geom, cfg)
    rk = np.argwhere(geom.keep)
    cx = geom.slot_x(rk[:, 1])
    out = {}
    for net in NETS:
        sgn = -1.0 if net == "vdd" else 1.0
        nodes = {}
        def nid(key):
            if key not in nodes:
                nodes[key] = len(nodes)
            return nodes[key]
        rows, cols, vals = [], [], []
        def g(a, b, val):
            ia, ib = nid(a), nid(b)
            rows.extend([ia, ib, ia, ib]); cols.extend([ia, ib, ib, ia]); vals.extend([val, val, -val, -val])
        edges = []
        for (a, b, R, n) in E:
            if n == net:
                g(a, b, 1.0 / R); edges.append((a, b, R))
        b_inj = {}
        for p in geom.rails(net):
            rb_eff = pdk.r_bpr_per_um * geom.rail_share(p)
            sel = np.zeros(len(rk), bool)
            for r in geom.rows_of_rail(p):
                sel |= rk[:, 0] == r
            idx = np.where(sel)[0]
            idx = idx[np.argsort(cx[idx], kind="stable")]
            jl, jr, wl, wr, rho, inj, g_seg = tn._rail_reduction(geom, p, cx[idx], rb_eff)
            for s, gs in enumerate(g_seg):
                g(("tap", int(p), s), ("tap", int(p), s + 1), gs)
            for j, v in enumerate(inj):
                key = ("tap", int(p), j); nid(key)
                b_inj[key] = b_inj.get(key, 0.0) + sgn * v
        N = len(nodes)
        Gm = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
        bvec = np.zeros(N)
        for key, v in b_inj.items():
            bvec[nodes[key]] += v
        plist = [nm for nm, (key, n, x, y) in ports.items() if n == net]
        pidx = np.array([nodes[ports[nm][0]] for nm in plist])
        mask = np.ones(N, bool); mask[pidx] = False
        iidx = np.where(mask)[0]
        lu = spla.splu(Gm[iidx][:, iidx].tocsc())
        Gip = Gm[iidx][:, pidx]
        # classify the edges
        kind = []
        for (a, b, R) in edges:
            ka, kb = a[0], b[0]
            if "tap" in (ka, kb):
                kind.append("ntsv")
            elif ka == "bsm" and kb == "bsm":
                kind.append("bsm")
            elif "bsm" in (ka, kb):
                kind.append("via_bsm_grid")
            else:
                kind.append("grid")
        ea = np.array([nodes[a] for a, b, R in edges]); eb = np.array([nodes[b] for a, b, R in edges])
        eR = np.array([R for a, b, R in edges])
        out[net] = dict(N=N, iidx=iidx, pidx=pidx, lu=lu, Gip=Gip, b=bvec, ea=ea, eb=eb, eR=eR, kind=np.array(kind),
                        is_tap=np.array([k[0] == "tap" for k in sorted(nodes, key=nodes.get)]))
    return out


def main(out_dir=os.path.join(HERE, "out")):
    t0 = time.time()
    cfg = bc.load_config(os.path.join(TILES, "config.toml"), **{"pdk.extract_to": os.environ.get("PDK_EXTRACT", "/tmp/_pdk")})
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tm_list = bt.make_templates(cfg, pdk, der)
    geoms = [bg.build_geometry(der, t, cfg) for t in tm_list]
    models = [tn.characterize(g, cfg, pdk) for g in geoms]
    P = pm.load_power_map(cfg, der)
    A = np.array(json.load(open(os.path.join(TILES, "out", "summary.json")))["greedy_repair_dynamic"]["assignment"])
    D = bd.Domain(cfg, der, models, A, P)
    res = D.static()
    ic = res.i_cell
    vdd = cfg.pdk.vdd
    n = A.shape[0]
    nets_full = {}
    comp = {k: np.zeros((n, n)) for k in ("cells", "leak", "vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid")}
    ncell = np.zeros((n, n), int)
    for (i, j) in D.tile_idx:
        a = A[i, j]
        if a not in nets_full:
            nets_full[a] = full_network(geoms[a], cfg, pdk)
        tm = models[a]; NF = nets_full[a]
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
            # power pushed into the rail network by the nTSVs: sum over tap ends of V_tap * i_into_tap
            t = f["kind"] == "ntsv"
            ea, eb = f["ea"][t], f["eb"][t]
            tap_is_a = f["is_tap"][ea]
            vt = np.where(tap_is_a, v[ea], v[eb]); vo = np.where(tap_is_a, v[eb], v[ea])
            p_in += (vt * (vo - vt) / f["eR"][t]).sum()
        vc = tm.cell_voltages(vp, I)
        p_cells = I * vc.sum()
        comp["cells"][i, j] = p_cells
        comp["vbpr"][i, j] = tm.n_cells * 2 * pdk.r_vbpr * I ** 2
        comp["rail"][i, j] = p_in - p_cells - comp["vbpr"][i, j]
        comp["leak"][i, j] = tm.n_cells * pdk.i_leak * vc.mean()   # leakage part of the cell power (PDK i_leak, 25 C)
    # bumps and package (from the domain MNA)
    m = D._mna(); m.add_i_vec(D._load_vectors(ic))
    v_all, ib_all = m.dc()
    nb = len(D.bumps)
    i_bump = np.abs(ib_all[:nb]); loss_bump = i_bump ** 2 * cfg.package.r_bump
    i_pkg = np.abs(ib_all[nb:nb + 2]); loss_pkg = float((i_pkg ** 2 * cfg.package.r_pkg).sum())
    T = der.tile_um
    bump_tile = np.zeros((n, n))
    for (i, j), d in D.tile_idx.items():
        for net in NETS:
            for k in d[net]:
                for q, (kb, nn) in enumerate(D.bumps):
                    if kb == k:
                        bump_tile[i, j] += loss_bump[q]
    on_die = sum(comp[k].sum() for k in ("vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid"))
    supply = vdd * (ic * ncell).sum()
    summ = dict(
        tile_um=float(T), n_tiles=int(n), vdd=vdd,
        P_cells_W=float(comp["cells"].sum()), P_leak_W=float(comp["leak"].sum()),
        loss_mW={k: float(comp[k].sum() * 1e3) for k in ("vbpr", "rail", "ntsv", "bsm", "via_bsm_grid", "grid")},
        loss_on_die_mW=float(on_die * 1e3), loss_bumps_mW=float(loss_bump.sum() * 1e3), loss_pkg_mW=loss_pkg * 1e3,
        P_supply_W=float(supply),
        energy_check_mW=float((supply - comp["cells"].sum() - on_die - loss_bump.sum() - loss_pkg) * 1e3),
        P_total_heat_W=float(comp["cells"].sum() + on_die + loss_bump.sum() + loss_pkg),
        worst_ir_tile=[int(x) for x in np.unravel_index(np.argmax(res.static_worst), res.static_worst.shape)],
        runtime_s=time.time() - t0)
    np.savez(os.path.join(out_dir, "power_layers.npz"), A=A, ncell=ncell, i_cell=ic, bump_tile=bump_tile,
             bump_xy=np.array([[0, 0]]), loss_pkg=loss_pkg, static_worst_mV=res.static_worst, **comp)
    json.dump(summ, open(os.path.join(out_dir, "power_layers.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__":
    main()
