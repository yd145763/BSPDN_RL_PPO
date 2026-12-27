"""
validate.py -- checks of the fast model against full circuits, at validation scale (config.scaled), where ngspice can
run the full netlist.

validate_tiles():  for every template, one tile on its own (bumps -> package -> ideal supply), static:
    A  full flat netlist, Python MNA          (reference for B..E)
    B  full flat netlist, ngspice
    C  hierarchical netlist (rail_model 'full', exact partition), ngspice
    D  hierarchical netlist (rail_model 'half': 4-port / 2-port regions tied only at the taps), ngspice
    E  reduced tap-level model (TileModel), Python      -> the model used at full size
validate_domain(): k x k tiles (mixed templates, non-uniform power) joined through the global grid, flat netlist
    (Python MNA + ngspice) against the reduced Domain, static and transient.  stitch=True also joins the BPR rails across
    the tile edges (continuous rails, shared edge rail): this measures the cost of the tile-edge cut used by the model.
"""
from __future__ import annotations
import math
import time
import numpy as np
from .circuit import Netlist, ngspice_probe
from .config import check_grid, scaled, cfg_copy
from .domain import Domain
from .geometry import build_geometry
from .templates import make_templates
from .tilenet import build_tile_netlist, characterize, add_package
from .powermap import scenario_waves, hot_mask


def fits_scaled(g):
    """False when the template's scaled pitch is so short that the slit KOZs leave a region (or an edge half-region) of a
    row without any cell, e.g. the slits at the 1.26 um pitch of the 0.1 scale.  Such templates are skipped in the scaled
    validation (the full-size template is fine; the check is of the model, not of the template)."""
    return int(g.extract()["cells_per_region"].min()) > 0


def setup_scaled(cfg0, pdk, scale=None, n_tiles=1):
    scale = scale or cfg0.validation.scale
    cfg = scaled(cfg0, scale)
    cfg = cfg_copy(cfg, **{"domain.n_tiles": n_tiles, "domain.size_um": cfg.domain.size_um / cfg0.domain.n_tiles * n_tiles})
    der = check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    return cfg, der, make_templates(cfg, pdk, der)


def validate_tiles(cfg0, pdk, scale=None, p_W_mm2=1.5, run_spice=True, verbose=True):
    """One row per template.  Besides the errors against the Python reference (A), every row compares the ngspice
    modes side by side: worst / mean drop, deck size and ngspice runtime of the flat (B), hierarchical full (C) and
    hierarchical 4-port (D) netlists, and the difference of each hierarchical mode to the flat one."""
    cfg, der, tmpls = setup_scaled(cfg0, pdk, scale)
    rows = []
    for t in tmpls:
        g = build_geometry(der, t, cfg)
        if not fits_scaled(g):
            print(f"{t.name}: skipped at this scale (the slit KOZs leave a {t.pitch:.2f} um region without cells)")
            continue
        tm = characterize(g, cfg, pdk)
        P = np.array([[p_W_mm2 * (der.tile_um * 1e-3) ** 2]])
        dom = Domain(cfg, der, [tm], [[0]], P)
        t0 = time.time()
        res = dom.static()
        ic = res.i_cell[0, 0]
        vE = tm.cell_voltages(res.vp[(0, 0)], ic)
        t_red = time.time() - t0
        nl, info = build_tile_netlist(g, cfg, pdk, ic)
        t0 = time.time()
        m = nl.mna(); v, _ = m.dc(); vv = dict(zip(m.names, v))
        t_py = time.time() - t0
        keys = list(info["cell_nodes"])
        a_n = [info["cell_nodes"][k][0] for k in keys]; b_n = [info["cell_nodes"][k][1] for k in keys]
        vA = np.array([vv[a] - vv[b] for a, b in zip(a_n, b_n)])
        vdd = pdk.vdd
        row = dict(template=t.name, cells=len(keys), elements=sum(nl.counts()[k] for k in ("R", "C", "I", "branches")),
                   worst_mV=(vdd - vA.min()) * 1e3, mean_mV=(vdd - vA.mean()) * 1e3,
                   worst_reduced_mV=(vdd - vE.min()) * 1e3,
                   err_reduced_uV=np.abs(vE - vA).max() * 1e6,
                   t_python_flat_s=t_py, t_reduced_s=t_red)
        if run_spice:
            n = len(keys)
            txtB = nl.spice_flat()
            vB, dtB = ngspice_probe(txtB, a_n + b_n)
            txtC, path, hi = nl.spice_hier()
            vC, dtC = ngspice_probe(txtC, [path(p) for p in a_n + b_n])
            nl2, _ = build_tile_netlist(g, cfg, pdk, ic, rail_model="half")
            txtD, path2, hi2 = nl2.spice_hier()
            vD, dtD = ngspice_probe(txtD, [path2(p) for p in a_n + b_n])
            dv = {"flat": vB[:n] - vB[n:], "hier_full": vC[:n] - vC[n:], "hier_4port": vD[:n] - vD[n:]}
            lines = {"flat": txtB, "hier_full": txtC, "hier_4port": txtD}
            tsp = {"flat": dtB, "hier_full": dtC, "hier_4port": dtD}
            for md in ("flat", "hier_full", "hier_4port"):
                row[f"worst_{md}_mV"] = (vdd - dv[md].min()) * 1e3
                row[f"mean_{md}_mV"] = (vdd - dv[md].mean()) * 1e3
            for md in ("flat", "hier_full", "hier_4port"):
                row[f"deck_lines_{md}"] = sum(1 for l in lines[md].splitlines() if l and not l.startswith("*"))
            for md in ("flat", "hier_full", "hier_4port"):
                row[f"t_spice_{md}_s"] = tsp[md]
            for md in ("hier_full", "hier_4port"):
                row[f"d_worst_{md}_vs_flat_uV"] = (row[f"worst_{md}_mV"] - row["worst_flat_mV"]) * 1e3
                row[f"d_max_{md}_vs_flat_uV"] = np.abs(dv[md] - dv["flat"]).max() * 1e6
                row[f"speedup_{md}"] = dtB / max(tsp[md], 1e-9)
            row.update(err_spice_flat_uV=np.abs(dv["flat"] - vA).max() * 1e6,
                       err_hier_full_uV=np.abs(dv["hier_full"] - vA).max() * 1e6,
                       err_hier_4port_uV=np.abs(dv["hier_4port"] - vA).max() * 1e6,
                       subckts_full=hi["subckts"], subckts_4port=hi2["subckts"], regions=hi["instances"],
                       t_spice_s=dtB + dtC + dtD)
        rows.append(row)
        if verbose:
            print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    return rows


def compare_modes(rows, file=None):
    """Side-by-side table of the validation modes, one block per template (rows from validate_tiles)."""
    out = []
    pr = lambda s="": out.append(s)
    spice = "worst_flat_mV" in rows[0]
    hdr = f"{'mode':>22s} | {'worst mV':>9s} | {'mean mV':>9s} | {'d worst uV':>10s} | {'max |dV| uV':>11s} | {'deck lines':>10s} | {'subckts':>7s} | {'time s':>8s} | {'speedup':>7s}"
    for r in rows:
        pr(f"== {r['template']}: {r['cells']} cells, {r['elements']} elements" + (f", {r['regions']} region instances" if spice else ""))
        pr(hdr); pr("-" * len(hdr))
        f = lambda x, w, d: f"{x:>{w}.{d}f}" if x is not None else f"{'-':>{w}s}"
        def line(name, worst, mean, dw, dmax, lines, sub, t, sp):
            pr(f"{name:>22s} | {f(worst, 9, 4)} | {f(mean, 9, 4)} | {f(dw, 10, 3)} | {f(dmax, 11, 3)} | "
               f"{(str(lines) if lines is not None else '-'):>10s} | {(str(sub) if sub is not None else '-'):>7s} | {f(t, 8, 3)} | {f(sp, 7, 2)}")
        line("python flat (ref)", r["worst_mV"], r["mean_mV"], 0.0, 0.0, None, None, r["t_python_flat_s"], None)
        line("reduced model", r["worst_reduced_mV"], None, (r["worst_reduced_mV"] - r["worst_mV"]) * 1e3, r["err_reduced_uV"],
             None, None, r["t_reduced_s"], None)
        if spice:
            line("ngspice flat", r["worst_flat_mV"], r["mean_flat_mV"], (r["worst_flat_mV"] - r["worst_mV"]) * 1e3,
                 r["err_spice_flat_uV"], r["deck_lines_flat"], None, r["t_spice_flat_s"], 1.0)
            for md, sub, lab in (("hier_full", "subckts_full", "ngspice hier (full)"), ("hier_4port", "subckts_4port", "ngspice hier (4-port)")):
                line(lab, r[f"worst_{md}_mV"], r[f"mean_{md}_mV"], r[f"d_worst_{md}_vs_flat_uV"], r[f"d_max_{md}_vs_flat_uV"],
                     r[f"deck_lines_{md}"], r[sub], r[f"t_spice_{md}_s"], r[f"speedup_{md}"])
        pr()
    pr("d worst / max |dV|: reduced and ngspice flat rows against python flat; ngspice hier rows against ngspice flat.")
    pr("speedup = ngspice flat time / this mode's time.")
    txt = "\n".join(out)
    print(txt, file=file)
    return txt


# ---------------------------------------------------------------------------------------------------------------------
def domain_netlist(cfg, der, pdk, geoms, A, ic, waves=None, hot=None, stitch=False):
    """Flat netlist of a k x k domain built from full tile netlists (validation scale)."""
    nl = Netlist("domain (flat)")
    k = len(A)
    T = der.tile_um
    port_nodes, infos, bumps, alias = {}, {}, [], {}
    for i in range(k):
        for j in range(k):
            g = geoms[A[i][j]]
            pre = f"T{i}_{j}_"
            if waves is None:
                _, info = build_tile_netlist(g, cfg, pdk, ic[i, j], pre=pre, nl=nl, testbench=False)
            else:
                key = "step" if hot[i, j] else "run"
                _, info = build_tile_netlist(g, cfg, pdk, 0.0, amp_cell=ic[i, j], wave=key, pre=pre, nl=nl, testbench=False)
            infos[(i, j)] = info
            for nm, (node, net, x, y) in info["ports"].items():
                if nm.startswith("BUMP"):
                    bumps.append((node, net))
                    continue
                key = (net, round(j * T + x, 5), round(i * T + y, 5))
                if key in port_nodes:
                    alias[node] = port_nodes[key]
                else:
                    port_nodes[key] = node
    if stitch:
        nr, ns = der.n_rows, der.n_slots
        for i in range(k):
            for j in range(k):
                if j + 1 < k:
                    for p in range(nr + 1):
                        alias[f"T{i}_{j + 1}_r{p}e0"] = f"T{i}_{j}_r{p}e1"
                if i + 1 < k:
                    for s in range(ns):
                        alias[f"T{i + 1}_{j}_r0s{s}"] = f"T{i}_{j}_r{nr}s{s}"
                    for e in (0, 1):
                        alias[f"T{i + 1}_{j}_r0e{e}"] = f"T{i}_{j}_r{nr}e{e}"
    f = nl.merge(alias)
    bumps = [(f(n), net) for n, net in bumps]
    for ij, info in infos.items():
        info["cell_nodes"] = {kk: (f(a), f(b)) for kk, (a, b) in info["cell_nodes"].items()}
    add_package(nl, cfg, bumps)
    if waves is not None:
        for key, (t, y) in waves.items():
            nl.wave(key, t, y)
    return nl, infos


def validate_domain(cfg0, pdk, assignment=((2, 5), (3, 4)), power_W_mm2=((2.0, 0.6), (1.2, 0.4)), scale=None,
                    run_spice=True, transient=True, t_stop=6e-9, dt=5e-12, t_step=2e-9, stitch_check=True, verbose=True,
                    spice_transient=False):
    """k x k validation domain.  Returns dict of results (errors in mV)."""
    A = np.array(assignment)
    k = len(A)
    cfg, der, tmpls = setup_scaled(cfg0, pdk, scale, n_tiles=k)
    cfg = cfg_copy(cfg, **{"power_map.t_step_ns": t_step * 1e9})
    geoms = {a: build_geometry(der, tmpls[a], cfg) for a in set(A.ravel().tolist())}
    models = {a: characterize(geoms[a], cfg, pdk) for a in geoms}
    mlist = [models.get(i) for i in range(len(tmpls))]
    P = np.array(power_W_mm2) * (der.tile_um * 1e-3) ** 2
    dom = Domain(cfg, der, mlist, A, P)
    t0 = time.time(); res = dom.static(); t_red = time.time() - t0
    ic = res.i_cell
    out = dict(templates=[[tmpls[a].name for a in row] for row in A], tile_um=der.tile_um, t_reduced_static_s=t_red)
    # monitor cells of every tile -> flat node names
    def monitor_nodes(infos):
        mn = {}
        for (i, j) in infos:
            tm = models[A[i, j]]
            rk = tm.cell_rk[tm.mon]
            mn[(i, j)] = [infos[(i, j)]["cell_nodes"][(int(r), int(s))] for r, s in rk]
        return mn
    # static, flat (Python) and stitched
    flat = {}
    for st in ((False, True) if stitch_check else (False,)):
        nl, infos = domain_netlist(cfg, der, pdk, geoms, A, ic, stitch=st)
        m = nl.mna(); v, _ = m.dc(); vv = dict(zip(m.names, v))
        mn = monitor_nodes(infos)
        flat[st] = {ij: np.array([vv[a] - vv[b] for a, b in mn[ij]]) for ij in mn}
        if not st:
            out["elements_flat"] = sum(nl.counts()[x] for x in ("R", "C", "I", "branches"))
            if run_spice:
                keys = sorted(mn)
                pa = [a for ij in keys for a, b in mn[ij]]; pb = [b for ij in keys for a, b in mn[ij]]
                vs, dts = ngspice_probe(nl.spice_flat(), pa + pb)
                n = len(pa); dv = vs[:n] - vs[n:]
                ofs = 0; sp_ = {}
                for ij in keys:
                    L = len(mn[ij]); sp_[ij] = dv[ofs:ofs + L]; ofs += L
                out["static_err_spice_vs_python_flat_mV"] = max(np.abs(sp_[ij] - flat[False][ij]).max() for ij in keys) * 1e3
                out["t_spice_static_s"] = dts
    vdd = pdk.vdd
    red = {(i, j): models[A[i, j]].monitor_voltages(res.vp[(i, j)], ic[i, j]) for i in range(k) for j in range(k)}
    out["static_worst_flat_mV"] = np.array([[(vdd - flat[False][(i, j)].min()) * 1e3 for j in range(k)] for i in range(k)])
    out["static_worst_reduced_mV"] = res.static_worst
    out["static_err_reduced_vs_flat_mV"] = max(np.abs(red[ij] - flat[False][ij]).max() for ij in red) * 1e3
    if stitch_check:
        out["static_worst_stitched_mV"] = np.array([[(vdd - flat[True][(i, j)].min()) * 1e3 for j in range(k)] for i in range(k)])
        out["static_err_cut_vs_stitched_mV"] = max(np.abs(flat[True][ij] - flat[False][ij]).max() for ij in red) * 1e3
    if transient:
        hot = hot_mask(cfg, P)
        tt = np.arange(0, t_stop + dt / 2, dt)
        W = scenario_waves(cfg, pdk, tt)
        t0 = time.time()
        res = dom.dynamic(pdk, res, t_stop=t_stop, dt=dt, top_k=len(models[A[0, 0]].mon))
        out["t_reduced_dynamic_s"] = time.time() - t0
        nl, infos = domain_netlist(cfg, der, pdk, geoms, A, ic, waves={kk: (tt, v) for kk, v in W.items()}, hot=hot)
        mn = monitor_nodes(infos)
        # flat transient, Python (trapezoidal, same step): worst monitor waveform of each tile
        m = nl.mna(); m.waves = dict(nl.waves)
        probes = sorted({p for ij in mn for ab in mn[ij] for p in ab})
        t0 = time.time()
        tf, V, _ = m.transient(t_stop, dt, probes=probes)
        out["t_flat_python_transient_s"] = time.time() - t0
        pidx = {p: q for q, p in enumerate(probes)}
        wf = {ij: np.array([V[pidx[a]] - V[pidx[b]] for a, b in mn[ij]]).min(0) for ij in mn}
        out["t"] = tf
        out["dyn_flat_worst_wave"] = wf
        out["dyn_reduced_worst_wave"] = {(i, j): res.v_hub[i, j] for i in range(k) for j in range(k)}
        out["dyn_worst_flat_mV"] = np.array([[(vdd - wf[(i, j)].min()) * 1e3 for j in range(k)] for i in range(k)])
        out["dyn_worst_reduced_mV"] = res.dyn_worst
        if run_spice and spice_transient:
            # ngspice on the worst monitor of each tile only (slow: ngspice needs ~1 s per time point at this size)
            sel = {ij: int(np.argmin(flat[False][ij])) for ij in mn}
            pa = [mn[ij][sel[ij]][0] for ij in sorted(mn)]; pb = [mn[ij][sel[ij]][1] for ij in sorted(mn)]
            (ts, Vs), dts = ngspice_probe(nl.spice_flat() + "\n.options method=trap", pa + pb, analysis="tran",
                                          tran=(dt, t_stop))
            n = len(pa)
            out["t_spice_transient_s"] = dts
            out["dyn_spice_worst_wave"] = {ij: (ts, Vs[q] - Vs[n + q]) for q, ij in enumerate(sorted(mn))}
            # python flat on the same cells, interpolated to the ngspice times
            err = 0.0
            for q, ij in enumerate(sorted(mn)):
                a, b = mn[ij][sel[ij]]
                vpy = np.interp(ts, tf, V[pidx[a]] - V[pidx[b]])
                err = max(err, np.abs(vpy - (Vs[q] - Vs[n + q])).max())
            out["dyn_err_spice_vs_python_flat_mV"] = err * 1e3
    if verbose:
        for kk, vv in out.items():
            if not isinstance(vv, dict) and not (isinstance(vv, np.ndarray) and vv.ndim == 1 and len(vv) > 10):
                print(f"{kk}: {np.round(vv, 4) if isinstance(vv, (float, np.ndarray)) else vv}")
    return out


def validate_transient_spice(cfg0, pdk, template=4, scale=0.04, t_stop=2e-9, dt=5e-12, t_step=0.5e-9, p_W_mm2=1.5,
                             verbose=True):
    """Small tile (ngspice transient is slow on the larger ones): the Python trapezoidal transient of the full flat
    netlist against ngspice, and the reduced quasi-static model against both.  Returns dict with waveforms."""
    A = np.array([[template]])
    cfg, der, tmpls = setup_scaled(cfg0, pdk, scale, n_tiles=1)
    cfg = cfg_copy(cfg, **{"power_map.t_step_ns": t_step * 1e9})
    g = build_geometry(der, tmpls[template], cfg)
    tm = characterize(g, cfg, pdk)
    models = [None] * len(tmpls); models[template] = tm
    P = np.array([[p_W_mm2 * (der.tile_um * 1e-3) ** 2]])
    dom = Domain(cfg, der, models, A, P)
    res = dom.static()
    res = dom.dynamic(pdk, res, t_stop=t_stop, dt=dt, top_k=len(tm.mon))
    tt = np.arange(0, t_stop + dt / 2, dt)
    W = scenario_waves(cfg, pdk, tt)
    hot = np.array([[True]])
    nl, infos = domain_netlist(cfg, der, pdk, {template: g}, A, res.i_cell, waves={k: (tt, v) for k, v in W.items()}, hot=hot)
    rk = tm.cell_rk[tm.mon]
    mn = [infos[(0, 0)]["cell_nodes"][(int(r), int(s))] for r, s in rk]
    m = nl.mna(); m.waves = dict(nl.waves)
    probes = sorted({p for ab in mn for p in ab})
    tf, V, _ = m.transient(t_stop, dt, probes=probes)
    pi = {p: q for q, p in enumerate(probes)}
    vpy = np.array([V[pi[a]] - V[pi[b]] for a, b in mn])
    pa, pb = [a for a, b in mn], [b for a, b in mn]
    (ts, Vs), dts = ngspice_probe(nl.spice_flat() + "\n.options method=trap", pa + pb, analysis="tran", tran=(dt, t_stop))
    n = len(pa)
    vsp = Vs[:n] - Vs[n:]
    vpy_i = np.array([np.interp(ts, tf, v) for v in vpy])
    out = dict(tile_um=der.tile_um, template=tmpls[template].name, cells=tm.n_cells, elements=sum(nl.counts()[k] for k in ("R", "C", "I", "branches")),
               t=ts, v_spice=vsp.min(0), v_python=vpy_i.min(0), v_reduced=np.interp(ts, res.t, res.v_hub[0, 0]),
               err_python_vs_spice_mV=np.abs(vpy_i - vsp).max() * 1e3,
               worst_spice_mV=(pdk.vdd - vsp.min()) * 1e3, worst_reduced_mV=float(res.dyn_worst[0, 0]),
               t_spice_s=dts)
    out["err_reduced_vs_spice_worst_wave_mV"] = np.abs(out["v_reduced"] - out["v_spice"]).max() * 1e3
    if verbose:
        for k, v in out.items():
            if not isinstance(v, np.ndarray):
                print(f"{k}: {round(v, 4) if isinstance(v, float) else v}")
    return out
