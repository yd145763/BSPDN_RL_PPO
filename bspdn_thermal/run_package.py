"""Step 3 driver - FEM + RC for lidded / lidless x board h = 10 W/m2K / R_ext = 20 K/W, plus a BEOL-thickness sensitivity.
Writes out/package_results.json, out/package_T_<case>.npz (nodal grid, used by the sub-models), figures in figs/."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gc
import fem_package as fp, rc_model as rc, stack as st, electrothermal as et

CASES = [("lidded", "h10"), ("lidded", "rext20"), ("lidless", "h10"), ("lidless", "rext20")]


def flows(pk, T, res):
    D = st.DIE_HALF
    out = dict(sink=res["Q_up_W"], board=res["Q_down_W"])
    tim = "TIM1" if pk.variant == "lidded" else "TIM"
    out["through_die_top_TIM"] = fp.layer_flux(pk, T, tim, lambda X, Y: (np.abs(X) < D) & (np.abs(Y) < D))
    out["down_from_die"] = -fp.layer_flux(pk, T, "Micro-bumps + underfill", lambda X, Y: (np.abs(X) < D) & (np.abs(Y) < D))
    if pk.variant == "lidded":
        out["lid_feet"] = fp.layer_flux(pk, T, "C4 bumps + underfill", lambda X, Y: st.lid_leg(X, Y))
    else:
        out["lid_feet"] = 0.0
    return out


def main(save=True):
    P = fp.load_power()
    R = {}; ET = {}
    for v, b in CASES:
        beol = "itf"
        if isinstance(b, tuple):
            pass
        key = f"{v}_{b}"
        t0 = time.time()
        pk, T, Tt, r = fp.run_case(v, b, P)
        r["flows_W"] = flows(pk, T, r)
        r["T_tile_feol_C"] = Tt.tolist()
        r["rc"] = rc.model(v, b, "itf", P=r["P_in_W"])
        R[key] = r
        np.savez_compressed(os.path.join(HERE, "out", f"package_T_{key}.npz"), x=pk.x, z=pk.z, G=pk.fem.grid(T),
                            zb=np.array([l["z0"] for l in pk.L] + [pk.L[-1]["z1"]]), names=np.array([l["name"] for l in pk.L]),
                            kz=pk.kz, kxy=pk.kxy)
        print(f"{key}: FEM T_mean {r['T_feol_mean_C']:.2f} max {r['T_feol_max_C']:.2f}  RC {r['rc']['T_feol_mean_C']:.2f}  "
              f"flows {{{', '.join(f'{k}: {x:.4f}' for k, x in r['flows_W'].items())}}}  bal {r['energy_balance_W']:.1e}  {time.time() - t0:.0f}s", flush=True)
        if b == "h10":                                   # electro-thermal iterations reuse this factorisation
            ET[key] = et.run(v, b, pk=pk)
            json.dump(ET, open(os.path.join(HERE, "out", "electrothermal.json"), "w"), indent=1, default=float)
        json.dump(R, open(os.path.join(HERE, "out", "package_results.json"), "w"), indent=1, default=float)
        del pk, T; gc.collect()
    # sensitivity: 10 um BEOL [P] instead of the GT2N 2.4 um
    gc.collect()
    pk, T, Tt, r = fp.run_case("lidded", "h10", P, beol="purdue")
    r["flows_W"] = flows(pk, T, r); r["rc"] = rc.model("lidded", "h10", "purdue", P=r["P_in_W"]); r["T_tile_feol_C"] = Tt.tolist()
    R["lidded_h10_beol10um"] = r
    print(f"beol 10um: FEM T_mean {r['T_feol_mean_C']:.2f} max {r['T_feol_max_C']:.2f}  RC {r['rc']['T_feol_mean_C']:.2f}", flush=True)
    if save:
        json.dump(R, open(os.path.join(HERE, "out", "package_results.json"), "w"), indent=1, default=float)
    return R


if __name__ == "__main__":
    main()
