"""Resistance and power heatmaps at every level, for the 10 x 10 chip (greedy-repair design, cap_mode does not matter: DC).

Definitions (the same at every level):
  effective resistance  R_eff of a unit (cell, region, tile) = loop resistance Vdd pin -> supply -> Vss pin seen by that
                        unit when it alone draws 1 A (spread evenly over its cells) and every other cell is off.
                        It is the drop in mV per mA of the unit's own current: everything between the unit and the ideal
                        supply is included (VBPR, BPR rail, nTSV, BSM, global grid, bumps, package).
  power consumption     P = I x V delivered to the cells of the unit in the static (all cells on) solution.
  PDN dissipation       loss of the unit = sum over its cells of I_cell x drop_cell.  Summed over the chip this is
                        exactly the I^2 R loss of the whole PDN (Tellegen: supply power - power into the cells); per unit
                        it is the share of the loss caused by the unit's current.
Levels:  cell   = every cell of a patch of the worst tile (around its worst cell)
         region = every region of the worst tile
         tile   = every tile of the chip
         chip   = every bump of the chip (current and I^2 R per bump) and the total loss split (on-die, bumps, package)
usage: python run_heatmaps.py  -> out/heatmaps.npz, out/heatmaps.json"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm, domain as bd
from bspdn_tiles.geometry import NETS, rail_net
from bspdn_tiles.circuit import MNA

def compute(cfg, pdk, der, tm_list, geoms, models, P, A, out_dir=os.path.join(HERE, "out")):
    """All maps for assignment A (n x n template indices).  Writes heatmaps.npz / heatmaps.json to out_dir, returns the summary."""
    t0 = time.time()
    A = np.asarray(A, int)
    D = bd.Domain(cfg, der, models, A, P)
    n = A.shape[0]
    vdd = cfg.pdk.vdd
    # ---- static, all cells on ---------------------------------------------------------------------------------------
    res = D.static()
    ic = res.i_cell
    m = D._mna(); m.add_i_vec(D._load_vectors(ic))
    v_all, ib_all = m.dc()
    drop = {}                                                   # (i, j) -> per-cell drop (V), order of tm.cell_rk
    for (i, j) in D.tile_idx:
        drop[(i, j)] = vdd - models[A[i, j]].cell_voltages(res.vp[(i, j)], ic[i, j])
    ncell = np.array([[models[A[i, j]].n_cells for j in range(n)] for i in range(n)])
    P_tile = np.array([[ic[i, j] * (vdd - drop[(i, j)]).sum() for j in range(n)] for i in range(n)])
    L_tile = np.array([[ic[i, j] * drop[(i, j)].sum() for j in range(n)] for i in range(n)])
    I_tot = (ic * ncell).sum()
    nb = len(D.bumps)
    i_bump = np.abs(ib_all[:nb])
    loss_bump = i_bump ** 2 * cfg.package.r_bump
    i_pkg = np.abs(ib_all[nb:nb + 2])
    loss_pkg = (i_pkg ** 2 * cfg.package.r_pkg).sum()
    print(f"static: I = {I_tot:.3f} A, P_cells = {P_tile.sum():.3f} W, PDN loss = {L_tile.sum() * 1e3:.2f} mW "
          f"(bumps {loss_bump.sum() * 1e3:.2f}, package {loss_pkg * 1e3:.2f}), check {(vdd * I_tot - P_tile.sum()) * 1e3:.2f} mW", flush=True)

    # bump coordinates (chip um)
    T = der.tile_um
    bxy = {}
    for (i, j), d in D.tile_idx.items():
        tmod = models[A[i, j]]
        for net in NETS:
            for k, (nm, x, y) in zip(d[net], tmod.ports[net]):
                if nm.startswith("BUMP"):
                    bxy[k] = (j * T + x, i * T + y, net)
    bump_xy = np.array([bxy[k][:2] for k, _ in D.bumps])
    bump_net = [net for _, net in D.bumps]

    # ---- tile level: R_eff of every tile (that tile alone draws 1 A) --------------------------------------------------
    K, M_, E = m._assemble()
    N = m.N
    lu_dom = spla.splu(K.tocsc())
    R_tile = np.zeros((n, n))
    for (i, j), d in D.tile_idx.items():
        tmod = models[A[i, j]]
        Ic = 1.0 / tmod.n_cells
        rhs = np.zeros(K.shape[0])
        for net in NETS:
            np.add.at(rhs, d[net], tmod.J[net] * Ic)
        x = lu_dom.solve(rhs)[:N]
        vp = {net: x[d[net]] for net in NETS}
        R_tile[i, j] = -tmod.cell_voltages(vp, Ic).mean()          # V per A of the tile's current
    print(f"tile R_eff done {time.time() - t0:.0f}s", flush=True)

    # ---- worst tile: the full backside network inside it + the rest of the chip ---------------------------------------
    i0, j0 = np.unravel_index(np.argmax(res.static_worst), res.static_worst.shape)
    g0, tm0 = geoms[A[i0, j0]], models[A[i0, j0]]
    md = MNA(D.node_names)                                       # the domain without tile (i0, j0)'s reduced block
    for (i, j), d in D.tile_idx.items():
        if (i, j) != (i0, j0):
            for net in NETS:
                md.add_block("G", d[net], models[A[i, j]].G[net])
    for (k, net) in D.bumps:
        md.add_branch(D.node_names[k], f"pkg_{net}", cfg.package.r_bump, cfg.package.l_bump)
    md.add_branch("pkg_vdd", "0", cfg.package.r_pkg, cfg.package.l_pkg, vdd)
    md.add_branch("pkg_vss", "0", cfg.package.r_pkg, cfg.package.l_pkg, 0.0)
    Kd, _, _ = md._assemble()
    Nd = Kd.shape[0]
    E_bs, ports = tn.backside_graph(g0, cfg)
    rk = tm0.cell_rk
    cx = g0.slot_x(rk[:, 1])
    big = {}                                                     # node key (net, key) -> index in the big system
    for net in NETS:                                             # the tile's ports are the domain nodes
        plist = [(nm, x, y) for nm, (key, nn, x, y) in ports.items() if nn == net]
        for (nm, _, _), k in zip(plist, D.tile_idx[(i0, j0)][net]):
            big[(net, ports[nm][0])] = int(k)
    rows, cols, vals = [], [], []
    cnt = [Nd]
    def nid(key):
        if key not in big:
            big[key] = cnt[0]; cnt[0] += 1
        return big[key]
    def g(a, b, val):
        ia, ib = nid(a), nid(b)
        rows.extend([ia, ib, ia, ib]); cols.extend([ia, ib, ib, ia]); vals.extend([val, val, -val, -val])
    cellinfo = {}                                                # net -> arrays per cell: p, jl, jr, wl, wr, self R
    for net in NETS:
        for (a, b, R, nn) in E_bs:
            if nn == net:
                g((net, a), (net, b), 1.0 / R)
        pr = np.zeros(len(rk), int); jl_ = np.full(len(rk), -1); jr_ = np.full(len(rk), -1)
        wl_ = np.zeros(len(rk)); wr_ = np.zeros(len(rk)); rs_ = np.zeros(len(rk))
        for p in g0.rails(net):
            rb = pdk.r_bpr_per_um * g0.rail_share(p)
            xt = g0.x_tap[net]
            for s in range(1, len(xt)):
                g((net, ("tap", int(p), s - 1)), (net, ("tap", int(p), s)), 1.0 / (rb * (xt[s] - xt[s - 1])))
            for r in g0.rows_of_rail(p):
                if net == "vdd" and g0.net_rail_of_row(r)[0] != p or net == "vss" and g0.net_rail_of_row(r)[1] != p:
                    continue
                idx = np.where(rk[:, 0] == r)[0]
                x = cx[idx]
                seg = np.searchsorted(xt, x)
                jl = np.where(seg > 0, seg - 1, -1); jr = np.where(seg < len(xt), seg, -1)
                xa = np.where(jl >= 0, xt[np.clip(jl, 0, None)], np.nan); xb = np.where(jr >= 0, xt[np.clip(jr, 0, len(xt) - 1)], np.nan)
                inner = (jl >= 0) & (jr >= 0)
                L = np.where(inner, xb - xa, 1.0)
                wl = np.where(inner, (xb - x) / L, (jl >= 0).astype(float))
                wr = np.where(inner, (x - xa) / L, (jr >= 0).astype(float))
                rs = np.where(inner, rb * (x - xa) * (xb - x) / L, rb * np.where(jl >= 0, x - xa, xb - x))
                pr[idx], jl_[idx], jr_[idx], wl_[idx], wr_[idx], rs_[idx] = p, jl, jr, wl, wr, rs
        cellinfo[net] = (pr, jl_, jr_, wl_, wr_, rs_)
    Nb = cnt[0]
    Kb = sp.coo_matrix((vals, (rows, cols)), shape=(Nb, Nb)).tocsc()
    Kd_pad = sp.bmat([[Kd, None], [None, sp.csc_matrix((Nb - Nd, Nb - Nd))]]).tocsc()
    Kbig = (Kd_pad + Kb).tocsc()
    lu = spla.splu(Kbig)
    print(f"big system {Nb} unknowns, factored {time.time() - t0:.0f}s", flush=True)

    # Z entries at the taps: diagonal and between neighbouring taps of a rail
    Zd, Zn = {}, {}
    for net in NETS:
        taps = sorted([k for k in big if k[0] == net and k[1][0] == "tap"], key=lambda k: (k[1][1], k[1][2]))
        tidx = np.array([big[k] for k in taps])
        for c0 in range(0, len(taps), 400):
            ch = taps[c0:c0 + 400]
            B = np.zeros((Nb, len(ch)))
            B[[big[k] for k in ch], np.arange(len(ch))] = 1.0
            Z = lu.solve(B)
            for q, k in enumerate(ch):
                p, jj = k[1][1], k[1][2]
                Zd[(net, p, jj)] = Z[big[k], q]
                nk = (net, ("tap", p, jj + 1))
                if nk in big:
                    Zn[(net, p, jj)] = Z[big[nk], q]
    print(f"tap impedances {time.time() - t0:.0f}s", flush=True)

    def zl(net, p, a, b):
        if a < 0 or b < 0:
            return 0.0
        return Zn[(net, p, min(a, b))] if a != b else Zd[(net, p, a)]

    # ---- cell level: R_eff of every cell of the worst tile -------------------------------------------------------------
    R_cell = np.full(len(rk), 2 * pdk.r_vbpr)
    R_rail = np.full(len(rk), 2 * pdk.r_vbpr)                    # part inside the region: VBPRs + rail to the taps
    for net in NETS:
        pr, jl, jr, wl, wr, rs = cellinfo[net]
        zz = np.array([wl[c] ** 2 * (Zd[(net, pr[c], jl[c])] if jl[c] >= 0 else 0) +
                       wr[c] ** 2 * (Zd[(net, pr[c], jr[c])] if jr[c] >= 0 else 0) +
                       2 * wl[c] * wr[c] * zl(net, pr[c], jl[c], jr[c]) for c in range(len(rk))])
        R_cell += rs + zz
        R_rail += rs
    print(f"cell R_eff done {time.time() - t0:.0f}s", flush=True)

    # ---- region level: R_eff of every region (region alone draws 1 A, evenly over its cells) ---------------------------
    reg = g0.region_of_slot[rk[:, 1]]
    nreg = g0.n_col + 1
    R_reg = np.full((g0.n_rows, nreg), np.nan); P_reg = np.full((g0.n_rows, nreg), np.nan); L_reg = np.full((g0.n_rows, nreg), np.nan)
    d0 = drop[(i0, j0)]
    for r in range(g0.n_rows):
        for jj in range(nreg):
            c = np.where((rk[:, 0] == r) & (reg == jj))[0]
            if not len(c):
                continue
            mm = len(c)
            tot = 2 * pdk.r_vbpr / mm
            for net in NETS:
                pr, jl, jr, wl, wr, rs = cellinfo[net]
                p = pr[c[0]]
                a, b = jl[c[0]], jr[c[0]]
                ia, ib_ = wl[c].sum() / mm, wr[c].sum() / mm          # tap currents per A of region current
                za = Zd[(net, p, a)] if a >= 0 else 0.0
                zb = Zd[(net, p, b)] if b >= 0 else 0.0
                zab = zl(net, p, a, b)
                # rail profile of this region's cells alone (exact chain between the taps, each cell 1/mm A)
                xs_ = cx[c]
                xt = g0.x_tap[net]; rb = pdk.r_bpr_per_um * g0.rail_share(p)
                if a >= 0 and b >= 0:
                    xa, xb = xt[a], xt[b]; Lr = xb - xa
                    u = xs_ - xa; v = xb - xs_
                    prof = np.array([(v[k] * u[u <= u[k]].sum() + u[k] * v[u > u[k]].sum()) for k in range(mm)]) * rb / Lr / mm
                else:
                    dd = (xs_ - xt[a]) if a >= 0 else (xt[b] - xs_)
                    prof = np.array([np.minimum(dd[k], dd).sum() for k in range(mm)]) * rb / mm
                vtap = np.array([za * ia + zab * ib_, zab * ia + zb * ib_])
                tot += prof.mean() + (wl[c].mean() * vtap[0] + wr[c].mean() * vtap[1])
            R_reg[r, jj] = tot
            P_reg[r, jj] = ic[i0, j0] * (vdd - d0[c]).sum()
            L_reg[r, jj] = ic[i0, j0] * d0[c].sum()
    print(f"region R_eff done {time.time() - t0:.0f}s", flush=True)

    # check: the worst tile drawing 1 A evenly in the big system must give the reduced model's R_tile
    Ic = 1.0 / tm0.n_cells
    rhs = np.zeros(Nb)
    for net in NETS:
        pr, jl, jr, wl, wr, rs = cellinfo[net]
        for side_j, side_w in ((jl, wl), (jr, wr)):
            ok = side_j >= 0
            np.add.at(rhs, [big[(net, ("tap", int(p), int(q)))] for p, q in zip(pr[ok], side_j[ok])], side_w[ok] * Ic)
    x = lu.solve(rhs)
    dchk = np.full(len(rk), 2 * pdk.r_vbpr * Ic)
    for net in NETS:
        pr, jl, jr, wl, wr, rs = cellinfo[net]
        vt = np.zeros(len(rk))
        for side_j, side_w in ((jl, wl), (jr, wr)):
            ok = side_j >= 0
            vt[ok] += side_w[ok] * x[[big[(net, ("tap", int(p), int(q)))] for p, q in zip(pr[ok], side_j[ok])]]
        dchk += vt + np.abs(tm0.rho[net]) * Ic
    print(f"check: R_tile big system {dchk.mean() * 1e3:.4f} mOhm vs reduced model {R_tile[i0, j0] * 1e3:.4f} mOhm", flush=True)

    # ---- cell patch around the worst cell ------------------------------------------------------------------------------
    wc = np.argmax(d0)
    rw, kw = rk[wc]
    jw = reg[wc]
    ks = np.where((g0.region_of_slot >= max(jw - 1, 0)) & (g0.region_of_slot <= min(jw + 1, nreg - 1)))[0]
    r_lo = int(np.clip(rw - 12, 0, g0.n_rows - 25)); r_hi = r_lo + 24
    shape = (r_hi - r_lo + 1, ks[-1] - ks[0] + 1)
    def patch(vals_):
        out = np.full(shape, np.nan)
        sel = (rk[:, 0] >= r_lo) & (rk[:, 0] <= r_hi) & (rk[:, 1] >= ks[0]) & (rk[:, 1] <= ks[-1])
        out[rk[sel, 0] - r_lo, rk[sel, 1] - ks[0]] = vals_[sel]
        return out
    cell_R = patch(R_cell); cell_Rin = patch(R_rail)
    cell_P = patch(ic[i0, j0] * (vdd - d0)); cell_L = patch(ic[i0, j0] * d0)

    np.savez(os.path.join(out_dir, "heatmaps.npz"),
             R_tile=R_tile, P_tile=P_tile, L_tile=L_tile, P_map=P, A=A,
             R_reg=R_reg, P_reg=P_reg, L_reg=L_reg,
             cell_R=cell_R, cell_Rin=cell_Rin, cell_P=cell_P, cell_L=cell_L,
             patch_origin=np.array([r_lo, ks[0]]), patch_rows=np.arange(r_lo, r_hi + 1), patch_slots=ks,
             bump_xy=bump_xy, bump_vdd=np.array([n_ == "vdd" for n_ in bump_net]), i_bump=i_bump, loss_bump=loss_bump,
             tsv_x=np.array(g0.xc), tile_um=T, row_h=g0.h, slot_w=g0.w, worst_tile=np.array([i0, j0]),
             worst_cell=np.array([rw, kw]))
    summ = dict(worst_tile=[int(i0), int(j0)], template=tm_list[A[i0, j0]].name,
                I_total_A=float(I_tot), P_cells_W=float(P_tile.sum()), P_supply_W=float(vdd * I_tot),
                loss_total_mW=float(L_tile.sum() * 1e3), loss_bumps_mW=float(loss_bump.sum() * 1e3), loss_pkg_mW=float(loss_pkg * 1e3),
                loss_on_die_mW=float((L_tile.sum() - loss_bump.sum() - loss_pkg) * 1e3),
                R_tile_mOhm=[float(R_tile.min() * 1e3), float(R_tile.max() * 1e3)],
                R_region_ohm=[float(np.nanmin(R_reg)), float(np.nanmax(R_reg))],
                R_cell_ohm=[float(R_cell.min()), float(R_cell.max())], R_cell_inside_region_ohm=[float(R_rail.min()), float(R_rail.max())],
                i_bump_mA=[float(i_bump.min() * 1e3), float(i_bump.max() * 1e3)],
                i_cell_nA=float(ic[i0, j0] * 1e9), P_cell_nW=[float(np.nanmin(cell_P) * 1e9), float(np.nanmax(cell_P) * 1e9)],
                runtime_s=time.time() - t0)
    json.dump(summ, open(os.path.join(out_dir, "heatmaps.json"), "w"), indent=1)
    return summ


if __name__ == "__main__":
    t0 = time.time()
    cfg = bc.load_config(os.path.join(HERE, "config.toml"), **({"pdk.extract_to": os.environ["PDK_EXTRACT"]} if os.environ.get("PDK_EXTRACT") else {}))
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tm_list = bt.make_templates(cfg, pdk, der)
    geoms = [bg.build_geometry(der, t, cfg) for t in tm_list]
    models = [tn.characterize(g, cfg, pdk) for g in geoms]
    P = pm.load_power_map(cfg, der)
    A = np.array(json.load(open(os.path.join(HERE, "out", "summary.json")))["greedy_repair_dynamic"]["assignment"])
    print(f"setup {time.time() - t0:.0f}s", flush=True)
    print(json.dumps(compute(cfg, pdk, der, tm_list, geoms, models, P, A), indent=1))
