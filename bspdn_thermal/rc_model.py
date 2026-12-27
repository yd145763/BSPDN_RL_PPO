"""Step 3b - analytical compact thermal-resistance (RC at steady state) model of the package.

Two branches from the heat-source plane (logic FEOL) to ambient:
  up   : die layers above the FEOL (1-D over the die area) -> TIM1 -> [lid: spreading block] -> TIM2 -> sink base (spreading)
         -> R_ca                       (lidless: die layers -> TIM -> sink base (spreading) -> R_ca)
  down : thinned Si, BSM, micro-bumps, interposer BEOL (1-D over the die) -> Si interposer (spreading block)
         -> C4 (1-D over the interposer) -> substrate (spreading block, anisotropic) -> board (h or R_ext)
Spreading blocks use the closed-form model of Lee, Song, Au & Moran (1995), "Constriction/spreading resistance model for
electronics packaging" (average source temperature), with the downstream resistance turned into an effective h on the
block's far face.  Square areas are replaced by circles of the same area.  Anisotropic plates: k = sqrt(kz kxy),
t' = t sqrt(kxy / kz).  The lid feet (a minor path) and the cavity air are not in this model.
Lidded only: a third path through the lid feet.  Heat that goes down into the substrate can spread sideways in the substrate
(radial conduction, kxy) to the lid foot ring, cross the adhesive and the Cu feet, and join the lid.  The FEM shows that
this path matters for a die this small, so the RC model has three nodes: J (FEOL), S (substrate top), Lid, plus ambient.
"""
import numpy as np
import stack as st

UM = 1e-6


def r_spread(a, b, t, k, h):
    """Lee et al. 1995: source radius a on a plate of radius b, thickness t, conductivity k, sink h on the far face.
    Returns (R_spreading, R_1D) in K/W, both on the plate area."""
    eps, tau, Bi = a / b, t / b, h * b / k
    lam = np.pi + 1.0 / (np.sqrt(np.pi) * eps)
    phi = (np.tanh(lam * tau) + lam / Bi) / (1.0 + lam / Bi * np.tanh(lam * tau))
    psi = 0.5 * (1.0 - eps) ** 1.5 * phi
    Rs = psi / (np.sqrt(np.pi) * k * a)
    R1 = t / (k * np.pi * b ** 2) + 1.0 / (h * np.pi * b ** 2)
    return Rs, R1


def eq_r(half_um):
    return np.sqrt((2 * half_um * UM) ** 2 / np.pi)


def model(variant="lidded", board="h10", beol="itf", P=0.5392):
    L = st.build(variant, beol)
    names = [l["name"] for l in L]
    A_die = (2 * st.DIE_HALF * UM) ** 2
    a_die = eq_r(st.DIE_HALF)
    i_f = next(i for i, l in enumerate(L) if l.get("role") == "feol")
    def r1d(l, A):
        return l["t"] * UM / (l["kz"] * A)
    br = {}
    # ---- up ----
    up = [(L[i_f]["name"] + " (half)", 0.5 * r1d(L[i_f], A_die))]
    for l in L[i_f + 1:]:
        if l["half"] == st.DIE_HALF:
            up.append((l["name"], r1d(l, A_die)))
    sink = L[-1]
    b_s = eq_r(st.SINK_HALF)
    h_s = 1.0 / (st.R_CA * np.pi * b_s ** 2)
    if variant == "lidded":
        lid = next(l for l in L if l["name"] == "Cu lid"); tim2 = next(l for l in L if l["name"] == "TIM2")
        b_l = eq_r(st.SUB_HALF)
        Rs_s, R1_s = r_spread(b_l, b_s, sink["t"] * UM, sink["kz"], h_s)
        R_sink = Rs_s + R1_s
        R_t2 = r1d(tim2, np.pi * b_l ** 2)
        h_l = 1.0 / ((R_t2 + R_sink) * np.pi * b_l ** 2)
        Rs_l, R1_l = r_spread(a_die, b_l, lid["t"] * UM, lid["kz"], h_l)
        up += [("Cu lid: spreading", Rs_l), ("Cu lid: 1-D", lid["t"] * UM / (lid["kz"] * np.pi * b_l ** 2)), ("TIM2", R_t2),
               ("Sink base: spreading", Rs_s), ("Sink base: 1-D", sink["t"] * UM / (sink["kz"] * np.pi * b_s ** 2)), ("R_ca", st.R_CA)]
    else:
        Rs_s, R1_s = r_spread(a_die, b_s, sink["t"] * UM, sink["kz"], h_s)
        up += [("Sink base: spreading", Rs_s), ("Sink base: 1-D", sink["t"] * UM / (sink["kz"] * np.pi * b_s ** 2)), ("R_ca", st.R_CA)]
    # ---- down ----
    dn = [(L[i_f]["name"] + " (half)", 0.5 * r1d(L[i_f], A_die))]
    for l in reversed(L[:i_f]):
        if l["half"] == st.DIE_HALF or l["name"] == "Interposer BEOL":
            dn.append((l["name"], r1d(l, A_die)))
    intp = next(l for l in L if l["name"].startswith("Si interposer")); c4 = next(l for l in L if l["name"].startswith("C4"))
    sub = L[0]
    b_i, b_b = eq_r(st.INT_HALF), eq_r(st.SUB_HALF)
    h_b = st.H_BOARD if board == "h10" else 1.0 / (st.R_EXT * (2 * st.SUB_HALF * UM) ** 2)
    k_sub = np.sqrt(sub["kz"] * sub["kxy"]); t_sub = sub["t"] * UM * np.sqrt(sub["kxy"] / sub["kz"])
    Rs_b, R1_b = r_spread(b_i, b_b, t_sub, k_sub, h_b)
    R_c4 = r1d(c4, np.pi * b_i ** 2)
    h_i = 1.0 / ((R_c4 + Rs_b + R1_b) * np.pi * b_i ** 2)
    Rs_i, R1_i = r_spread(a_die, b_i, intp["t"] * UM, intp["kz"], h_i)
    dn += [("Si interposer: spreading", Rs_i), ("Si interposer: 1-D", intp["t"] * UM / (intp["kz"] * np.pi * b_i ** 2)),
           ("C4 + underfill", R_c4), ("Substrate: spreading", Rs_b),
           ("Substrate: 1-D", t_sub / (k_sub * np.pi * b_b ** 2)), ("Board", 1.0 / (h_b * np.pi * b_b ** 2))]
    R_up = sum(r for _, r in up); R_dn = sum(r for _, r in dn)
    out = dict(variant=variant, board=board, beol=beol, up=up, down=dn)
    if variant != "lidded":
        # lidless: nodes J, S (substrate top), B (sink base); the air gap between the substrate (outside the die) and the
        # sink base is a weak third path (k_air 0.026, est.)
        i_ts = [n for n, _ in up].index("Sink base: spreading")
        Ra = sum(r for _, r in up[:i_ts + 1]); Rb = sum(r for _, r in up[i_ts + 1:])
        i_c4 = [n for n, _ in dn].index("C4 + underfill")
        Rc = sum(r for _, r in dn[:i_c4 + 1]); Rd = sum(r for _, r in dn[i_c4 + 1:])
        gap_sub = (L[-1]["z0"] - c4["z0"]) * UM; gap_int = (L[-1]["z0"] - next(l for l in L if l.get("role") == "ubump")["z0"]) * UM
        A_sub_out = (2 * st.SUB_HALF * UM) ** 2 - (2 * st.INT_HALF * UM) ** 2
        A_int_out = (2 * st.INT_HALF * UM) ** 2 - A_die
        Re = 1.0 / (st.K_AIR * A_sub_out / gap_sub + st.K_AIR * A_int_out / gap_int)
        G = np.zeros((3, 3)); bb = np.zeros(3)
        def con(i, j, R):
            G[i, i] += 1 / R
            if j is None:
                return
            G[j, j] += 1 / R; G[i, j] -= 1 / R; G[j, i] -= 1 / R
        con(0, 2, Ra); con(2, None, Rb); con(0, 1, Rc); con(1, None, Rd); con(1, 2, Re)
        bb[0] = P
        dT = np.linalg.solve(G, bb)
        out.update(R_up=R_up, R_down=R_dn, R_ja=dT[0] / P, T_feol_mean_C=st.T_AMB + dT[0], up_fraction=dT[2] / Rb / P,
                   Q_W=dict(sink=dT[2] / Rb, board=dT[1] / Rd, lid_feet=0.0, air_gap=(dT[1] - dT[2]) / Re,
                            through_die_top_TIM=(dT[0] - dT[2]) / Ra, down_from_die=P - (dT[0] - dT[2]) / Ra),
                   R_nodes=dict(Ra=Ra, Rb=Rb, Rc=Rc, Rd=Rd, Re_air=Re))
        return out
    # three-node network: J -(a)- Lid -(b)- amb ; J -(c)- S -(d)- amb ; S -(e)- Lid
    names_up = [n for n, _ in up]
    k_lid = names_up.index("Cu lid: 1-D")
    Ra = sum(r for _, r in up[:k_lid - 1]) + up[k_lid - 1][1]          # die layers + TIM1 + lid spreading
    Rb = sum(r for _, r in up[k_lid:])                                  # lid 1-D + TIM2 + sink + R_ca
    i_c4 = [n for n, _ in dn].index("C4 + underfill")
    Rc = sum(r for _, r in dn[:i_c4 + 1])
    Rd = sum(r for _, r in dn[i_c4 + 1:])
    r1, r2 = eq_r(st.INT_HALF), eq_r(0.5 * (st.LEG_IN + st.SUB_HALF))
    A_ring = (2 * st.SUB_HALF * UM) ** 2 - (2 * st.LEG_IN * UM) ** 2
    lid = next(l for l in L if l["name"] == "Cu lid")
    z_leg = (lid["z0"] - next(l for l in L if l["name"].startswith("C4"))["z1"]) * UM
    Re_parts = [("Substrate radial to the ring", np.log(r2 / r1) / (2 * np.pi * sub["kxy"] * sub["t"] * UM)),
                ("Lid adhesive", c4["t"] * UM / (st.K_ADH * A_ring)), ("Cu lid feet", z_leg / (400 * A_ring)),
                ("Lid radial ring to centre", np.log(r2 / a_die) / (2 * np.pi * 400 * lid["t"] * UM))]
    Re = sum(r for _, r in Re_parts)
    G = np.zeros((3, 3)); b = np.zeros(3)                                # unknowns: J, S, Lid (rise above ambient)
    def con(i, j, R):
        G[i, i] += 1 / R
        if j is None:
            return
        G[j, j] += 1 / R; G[i, j] -= 1 / R; G[j, i] -= 1 / R
    con(0, 2, Ra); con(2, None, Rb); con(0, 1, Rc); con(1, None, Rd); con(1, 2, Re)
    b[0] = P
    dT = np.linalg.solve(G, b)
    Q_board = dT[1] / Rd; Q_sink = dT[2] / Rb; Q_feet = (dT[1] - dT[2]) / Re; Q_tim1 = (dT[0] - dT[2]) / Ra
    out.update(R_up=R_up, R_down=R_dn, R_ja=dT[0] / P, T_feol_mean_C=st.T_AMB + dT[0], up_fraction=Q_sink / P,
               Q_W=dict(sink=Q_sink, board=Q_board, lid_feet=Q_feet, through_TIM1=Q_tim1, down_from_die=P - Q_tim1),
               lid_feet=Re_parts, R_nodes=dict(Ra=Ra, Rb=Rb, Rc=Rc, Rd=Rd, Re=Re))
    return out


if __name__ == "__main__":
    for v in ("lidded", "lidless"):
        for b in ("h10", "rext20"):
            r = model(v, b)
            print(v, b, f"T {r['T_feol_mean_C']:.2f} C", {k: round(x, 4) for k, x in r["Q_W"].items()})
