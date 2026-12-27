"""verify.py -- the trained policy on the project's power map: design, references, full FEM check, GDS, figures.

    python verify.py lidded            (about 5 min: local search 2-4 min, FEM loop ~2 min, GDS)
    python verify.py lidless

Steps
 1. RL design (greedy policy, 3 refinement steps) for the project map (177 W/cm2 peak) and the same map scaled to 200 W/cm2.
 2. References on the same fast model and cost: cheapest-fit and local search (coordinate descent).
 3. Full check of the RL design: bspdn_coupled.electrothermal with the package FEM (per-tile keff of each option),
    R(T) + leakage(T), 2 loops -> IR drop map at the operating temperature and FEOL temperature map; compared with the
    fast model the RL was trained on.
 4. GDS of the RL design (whole die, one tile cell per option used) -> out/rl_design_<package>.gds
 5. out/verify_<package>.json and figures in figs/.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb, env as en, search as se, train as tr, plots as pl
import coupled as cp


def keff_tab(lib):
    """keff of every option = keff of its pitch x slit template (keep-out mode and BSM strap width do not change the
    unit cells of bspdn_coupled.keff_table: the BSM cell is the ITF level stack at the column pitch)."""
    base = cp.Ctx.__new__(cp.Ctx)
    seen, tab = {}, {}
    import dataclasses
    cfg = lib.cfgs[0]
    class _C: pass
    c = _C(); c.cfg = cfg; c.der = lib.der
    c.tmpls = []
    for t in lib.tmpls:
        bn = t.name.rsplit("_", 1)[0]
        if bn not in seen:
            seen[bn] = len(c.tmpls); c.tmpls.append(dataclasses.replace(t, name=bn))
    T = cp.keff_table(c, verbose=False)
    for t in lib.tmpls:
        tab[t.name] = T[t.name.rsplit("_", 1)[0]]
    return tab


def write_gds(lib, A, path):
    import gdstk
    from bspdn_tiles import layout as ly
    glib = ly._new_library(lib.cfg)
    cell = ly._cell_def(glib, lib.pdk, gdstk, lib.cfg)
    tc = {a: ly.tile_cell(glib, lib.geoms[a], lib.pdk, lib.cfgs[a], cell=cell) for a in sorted(set(A.ravel().tolist()))}
    top = glib.new_cell("BSPDN_RL_DIE")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            top.add(gdstk.Reference(tc[int(A[i, j])], (j * lib.der.tile_um, i * lib.der.tile_um)))
    glib.write_gds(path)
    return path


def summary(lib, m, A):
    o = lib.opts
    return dict(cost=m["cost"], dT_penalty=float(m["pen_dT"].sum()), design_cost=m["design_cost"], worst_IR_mV=m["worst_mV"], worst_IR_pct=m["worst_pct"],
                dT_max_K=m["dT_max"], ntsv=m["ntsv"], cells_lost=m["cells_lost"], max_util=m["max_util"],
                ir_ok=m["ir_ok"], limit_ok=m["limit_ok"], dT_ok=m["dT_ok"], fit_ok=m["fit_ok"],
                tiles_over_budget=int((m["pen_ir"] > 0).sum()),
                n_slit_first=int(sum(o[a].keepout == "none" for a in A.ravel())),
                n_wide_bsm=int(sum(o[a].bsm_w > 0.3 for a in A.ravel())),
                pitch_count={f"{p:.1f}": int(sum(abs(o[a].pitch - p) < 1e-6 for a in A.ravel())) for p in sorted({x.pitch for x in o})},
                slit_count={f"{s:.0f}": int(sum(o[a].slit_nm == s for a in A.ravel())) for s in sorted({x.slit_nm for x in o})},
                assignment=A.tolist(), names=[o[a].name for a in sorted(set(A.ravel().tolist()))])


def main(package="lidded", do_search=True, do_fem=True, do_gds=True):
    t0 = time.time()
    lib = lb.Lib()
    env = en.BSPDNEnv(lib, package)
    agent = tr.load_agent(package)
    out = dict(package=package, maps={})
    designs = {}
    for tag, scale in (("project", 1.0), ("200Wcm2", 200.0 / (lib.P.max() / lib.tile_cm2))):
        P = lib.P * scale
        t1 = time.time()
        A_rl = se.policy_design(env, agent, P)
        t_rl = time.time() - t1
        env.reset(P=P)
        res = {"RL": (A_rl, se.settle(env, A_rl))}
        A_c = se.cheapest_fit(env); res["cheapest"] = (A_c, se.settle(env, A_c))
        if do_search:
            t1 = time.time()
            A_ls = se.local_search(env, A_rl)
            res["RL + local search"] = (A_ls, se.settle(env, A_ls))
            t_ls = time.time() - t1
        else:
            t_ls = None
        out["maps"][tag] = dict(peak_W_cm2=float(P.max() / lib.tile_cm2), total_mW=float(P.sum() * 1e3),
                                t_rl_s=t_rl, t_search_s=t_ls,
                                designs={k: summary(lib, m, A) for k, (A, m) in res.items()})
        designs[tag] = (P, res)
        print(f"[{tag}] " + "; ".join(f"{k}: cost {m['cost']:.1f}, IR {m['worst_mV']:.1f} mV, dT {m['dT_max']:.1f} K" for k, (A, m) in res.items()), flush=True)
    # ---- full FEM electro-thermal check of the RL design on the project map
    if do_fem:
        A = designs["project"][1]["RL"][0]
        tab = keff_tab(lib)
        pk = cp.fem(package, "h10", A, tab, lib.names)
        r = cp.electrothermal(lib, A, pk, n_iter=2, verbose=True)
        h = r["history"][-1]
        Tl = r["Tl_final"]["feol"]
        m_fast = designs["project"][1]["RL"][1]
        out["fem_check"] = dict(worst_IR_mV=h["worst_IR_mV"], T_feol_max_C=h["T_feol_max_C"], T_feol_mean_C=h["T_feol_mean_C"],
                                tile_T_max_C=float(Tl.max()),
                                fast_worst_IR_mV=m_fast["worst_mV"], fast_tile_T_max_C=float(m_fast["T"].max()),
                                ir_map_mV=h["drop"].tolist(), T_tile_C=Tl.tolist(), loop_gain=r["loop_gain"],
                                max_abs_IR_diff_mV=float(np.abs(h["drop"] - m_fast["drop"]).max()),
                                max_abs_T_diff_K=float(np.abs(Tl - m_fast["T"]).max()))
        print(f"FEM check: IR {h['worst_IR_mV']:.2f} mV (fast {m_fast['worst_mV']:.2f}), tile T max {Tl.max():.2f} C "
              f"(fast {m_fast['T'].max():.2f}), FEOL element max {h['T_feol_max_C']:.2f} C", flush=True)
        del pk
    if do_gds:
        p = write_gds(lib, designs["project"][1]["RL"][0], os.path.join(lb.OUT, f"rl_design_{package}.gds"))
        out["gds"] = os.path.basename(p)
        out["gds_MB"] = os.path.getsize(p) / 1e6
    json.dump(out, open(os.path.join(lb.OUT, f"verify_{package}.json"), "w"), indent=1, default=float)
    pl.all_figs(lib, env, package, designs, out)
    print(f"done in {time.time() - t0:.0f} s")
    return out, designs


def replot(package):
    """Redraw the figures from out/verify_<package>.json (no search, no FEM)."""
    lib = lb.Lib(verbose=False)
    env = en.BSPDNEnv(lib, package)
    out = json.load(open(os.path.join(lb.OUT, f"verify_{package}.json")))
    designs = {}
    for tag, d in out["maps"].items():
        P = lib.P * d["peak_W_cm2"] / (lib.P.max() / lib.tile_cm2)
        env.reset(P=P)
        designs[tag] = (P, {k: (np.array(v["assignment"]), se.settle(env, np.array(v["assignment"]))) for k, v in d["designs"].items()})
        for k, (A, m) in designs[tag][1].items():
            d["designs"][k] = summary(lib, m, A)
    json.dump(out, open(os.path.join(lb.OUT, f"verify_{package}.json"), "w"), indent=1, default=float)
    return pl.all_figs(lib, env, package, designs, out)


if __name__ == "__main__":
    pkg = sys.argv[1] if len(sys.argv) > 1 else "lidded"
    replot(pkg) if "--plots-only" in sys.argv else main(pkg)
