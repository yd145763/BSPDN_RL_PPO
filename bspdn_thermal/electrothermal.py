"""Step 4b - electro-thermal iterations on the whole package (global model, every tile).

  PDN loss  : every metal loss scales with its resistance at fixed current, R(T) = R0 [1 + beta (T - T0)],
              beta = 0.0039 /K (Cu; Todri-Sanial & Tan Ch. 8 Eq. 8.8), T0 = 25 C, taken in the layer where the loss is
              (FEOL for BPR/VBPR, thinned Si for nTSVs, BSM layer for BSM/vias/grid, micro-bump layer for bumps).
              The same beta is used for Ru (BPR) and Mo (slit nTSV) fill (est.; their bulk TCRs are close to Cu's).
  leakage   : subthreshold model of Lim (2013) Ch. 10, Isub = k W exp(-Vth / (n V_theta)) (1 - exp(-Vdd / V_theta)),
              V_theta = k_B T / q, calibrated so that it equals the PDK leakage (i_leak of nand2_x1) at 25 C.
              Vth = 0.25 V and n = 1.5 are estimates (svt flavour; not in the PDK files used here).
  dynamic   : the switching part of the cell power does not depend on T.
Iterate: T_k -> powers(T_k) -> T_{k+1}.  Thermal-runaway check of Lim Ch. 10 (criteria of their ref. [34]).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fem_package as fp, stack as st

BETA, T0 = 0.0039, 25.0
VTH, NSUB, VDD = 0.25, 1.5, 0.7
KB_Q = 8.617333e-5


def leak_factor(Tc):
    vt, vt0 = KB_Q * (Tc + 273.15), KB_Q * (T0 + 273.15)
    return np.exp(VTH / (NSUB * vt0) - VTH / (NSUB * vt)) * (1 - np.exp(-VDD / vt)) / (1 - np.exp(-VDD / vt0))


def sources_at(P, Tl):
    """Per-tile sources for layer temperatures Tl[role] (n x n, C)."""
    s = lambda role: 1 + BETA * (Tl[role] - T0)
    dyn = P["cells"] - P["leak"]
    cells = dyn + P["leak"] * leak_factor(Tl["feol"])
    src = dict(feol=cells + (P["vbpr"] + P["rail"]) * s("feol"), tsi=P["ntsv"] * s("tsi"),
               bsm=(P["bsm"] + P["via_bsm_grid"] + P["grid"]) * s("bsm"), ubump=P["bump_tile"] * s("ubump"),
               substrate=np.full_like(P["cells"], float(P["loss_pkg"]) / 100) * s("substrate"))
    parts = dict(dynamic=float(dyn.sum()), leakage=float((P["leak"] * leak_factor(Tl["feol"])).sum()),
                 pdn_on_die=float(((P["vbpr"] + P["rail"]) * s("feol") + P["ntsv"] * s("tsi") +
                                   (P["bsm"] + P["via_bsm_grid"] + P["grid"]) * s("bsm")).sum()),
                 bumps_pkg=float((P["bump_tile"] * s("ubump")).sum() + (float(P["loss_pkg"]) / 100 * s("substrate")).sum()))
    return src, parts


def run(variant, board, n_iter=3, pk=None):
    P = fp.load_power()
    pk = pk or fp.Package(variant, board)
    roles = ("feol", "tsi", "bsm", "ubump", "substrate")
    Tl = {r: np.full((10, 10), T0) for r in roles}
    hist = []
    for k in range(n_iter + 1):
        src, parts = sources_at(P, Tl)
        T, bal = pk.solve(src)
        Tl = {r: pk.tile_T(T, r) for r in roles}
        Tmax = float(T[pk.fem.mesh.t[:, pk.lay == pk.role_layer("feol")]].max())
        hist.append(dict(iteration=k, P_total_W=bal["P_in_W"], **parts, T_feol_max_C=Tmax, T_feol_mean_C=float(Tl["feol"].mean()),
                         energy_balance_W=bal["energy_balance_W"]))
        print(variant, board, hist[-1], flush=True)
    # runaway check (Lim Ch. 10): runaway when the power increment exceeds the increment of the package's heat-removal
    # ability (T_max - T_a) / R_t.  Linearised: loop gain g = R_t dP/dT_max; runaway if g >= 1.
    Rt = (hist[0]["T_feol_max_C"] - st.T_AMB) / hist[0]["P_total_W"]
    dPdT = (hist[1]["P_total_W"] - hist[0]["P_total_W"]) / (hist[0]["T_feol_max_C"] - T0)
    g = Rt * dPdT
    return dict(variant=variant, board=board, history=hist, R_t_KperW=Rt, dP_dT_W_per_K=dPdT, loop_gain=g, runaway=bool(g >= 1.0),
                converged_dT_last_K=abs(hist[-1]["T_feol_max_C"] - hist[-2]["T_feol_max_C"]),
                model=dict(beta=BETA, T0=T0, Vth=VTH, n=NSUB, Vdd=VDD, leak_factor_85C=float(leak_factor(85.0))))


if __name__ == "__main__":
    out = {}
    for v, b in (("lidded", "h10"), ("lidless", "h10")):
        out[f"{v}_{b}"] = run(v, b)
    json.dump(out, open(os.path.join(HERE, "out", "electrothermal.json"), "w"), indent=1, default=float)
