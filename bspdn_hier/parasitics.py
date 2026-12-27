"""
parasitics.py -- the capacitance models behind every C in the cell -> region -> tile -> chip BSPDN model, each one taken from
a paper or book in the project folder.  Units: SI unless the name says otherwise (_um, _nm, _cm3, per_um).

  element                                        level   model / source (file in the project folder)
  ---------------------------------------------  ------  -------------------------------------------------------------------
  intrinsic device C (gate-channel, overlap,     cell    BSIM-CMG card of the GT2N PDK (CGSO/CGSL/CFS hold the outer fringe and
  outer fringe incl. S/D-epi-to-gate)                    the epi-to-gate facing area that Kim et al. single out), calibrated to
                                                         the Liberty pin caps.  Kim et al., "Performance, Power and Area of
                                                         Standard Cells in Sub 3 nm Node Using Buried Power Rail", TED 2022
                                                         (Performance_Power_and_Area_...pdf), Sec. III: Cgg of NSFETs grows with
                                                         channels, overlap and outer fringe; large Cpara from the S/D-epi-gate area.
  backside power connection (BPC) to gate        cell    Liu et al., "Modeling the Parasitic Capacitance of Nanosheet FETs With
  coupling: BPR / TSVM / BSC                             Backside Power Delivery Network", TED 72(9) 2025 (Modeling_the_Parasitic_
                                                         Capacitance_...pdf): the BPC adds C between gate and the source-side
                                                         BPC equal to 14.1 % (BPR), 19.4 % (TSVM), 7.4 % (BSC) of Cgs_para.
                                                         -> C_gs,BPC = f/(1-f) * C_ov,source-side, f from bpc_fraction().
  front-side rail to signal coupling             cell    Kim et al. TED 2022 (above), Sec. III: moving the rails into the BPR
                                                         lowers Cpin by 1 % (INV) to 2 % (DFF); Beyond Backside Power (Beyond_
                                                         Backside_Power_...pdf): up to 10 % lower pin cap with backside pins.
                                                         -> only for an FSPDN reference cell: C = fs_rail_frac * Cpin; 0 in BSPDN.
  BPR-to-BPR (Vdd-Vss) coupling                  region  Hwang, Kim, Fan, Kim, Drewniak, "Modeling of On-Chip Power Distribution
  BSM-to-BSM, BM4-to-BM4, BRDL-to-BRDL coupling  tile /  Network", ch. 5 of Noise Coupling in System-on-Chip (Modeling of On-Chip
                                                 chip    Power Distribution Network_...pdf), Sec. 5.3.2: interdigitated power /
                                                         ground lines, conformal mapping, eq. (5.8) air-filled C per half-plane
                                                         ε0 K(k')/2K(k) with k = cos(wπ/2p), eq. (5.9) sidewall ε t/s, eq. (5.11).
                                                         Used here in the homogeneous-dielectric limit (dielectric height >> s,
                                                         no substrate term), with ER of the layer's dielectric from the GT2N ITF.
  nTSV MOS capacitance (metal / liner / Si       tile    Bandyopadhyay, Han, Swaminathan, "Rigorous Electrical Modeling of TSVs
  depletion, voltage dependent)                          With MOS Capacitance Effects", TCPMT 1(6) 2011 (Rigorous_Electrical_
                                                         Modeling_...pdf): eqs. (1)-(3), (8)-(11), cylindrical Poisson solved
                                                         numerically, low-frequency C-V (what a PDN TSV follows, Sec. II).
                                                         Applying it to nano-TSVs is a project extension, not a claim of the paper.
  nTSV-to-nTSV (Vdd-Vss) coupling through Si     tile    Satheesh & Salman, "Effect of TSV Fabrication Technology on Power
                                                         Distribution in 3D ICs", GLSVLSI 2013 (2483028.2483111.pdf), Fig. 4 and
                                                         eqs. (6)-(8): C_tsv -- (C_si || R_si) -- C_tsv, C_si = π ε_si H / acosh(P/W),
                                                         R_si = ε_si ρ_si / C_si.  C_tsv is replaced by the MOS capacitance above.
  nTSV liner capacitance (oxide only)            tile    Satheesh & Salman eq. (6) / Hwang et al. eq. (5.4): 2π ε_ox H / ln(r_ox/r_m).

  Slit nTSVs (Zhao et al., IEEE TED 71(12) 2024: Mo-filled slit, 40 x 420 nm, SiO2 liner):
  slit_mos_cap keeps the Bandyopadhyay metal / liner / p-Si model with the liner as planar plates on the mid-liner
  perimeter 2(w + l) + 4 t, and the Si depletion solved around the slit's equivalent cylinder r_eq = (w_out + l_out)/4
  (the depletion region is wider than the slit, so it sees a strip).  The nTSV-to-nTSV coupling through Si keeps Satheesh &
  Salman eqs. (7)-(8) with the slit's equivalent-cylinder diameter d_eq = (w_out + l_out) / 2 (conformal-mapping radius of
  a thin strip, l/4).  ntsv_pair(..., shape="slit") uses these; shape="round" is the earlier cylindrical model.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import ellipk
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

EPS0 = 8.854187817e-12
Q = 1.602176634e-19
KB = 1.380649e-23
EPS_SI = 11.7 * EPS0            # Bandyopadhyay uses 11.9; Satheesh & Salman 1.05e-10 F/m (= 11.86 eps0)
NI_CM3 = 1.18e10                # Bandyopadhyay et al. (300 K)
CHI_SI, EG_SI = 4.05, 1.12      # electron affinity (V), band gap (eV)


# =====================================================================================================================
# cell level: Liu et al. TED 2025, Kim et al. TED 2022
# =====================================================================================================================
BPC_FRACTION = {"BPR": 0.141, "TSVM": 0.194, "BSC": 0.074}     # share of Cgs_para (Liu et al. 2025, abstract + Sec. V-A)
FS_RAIL_FRAC = 0.015                                           # Kim et al. 2022: rails -> BPR cut Cpin by 1-2 %


def bpc_fraction(kind="BPR"):
    """Multiplier on the source-side overlap/fringe capacitance for the gate-to-BPC coupling: f / (1 - f) (Liu et al.).
    kind: 'BPR' (GT2N: VBPR from the BPR to the S/D contact), 'TSVM', 'BSC', or None for no BPC coupling."""
    if not kind:
        return 0.0
    f = BPC_FRACTION[kind.upper()]
    return f / (1.0 - f)


# =====================================================================================================================
# coplanar Vdd / Vss lines: Hwang et al., eqs. (5.8), (5.9), (5.11)
# =====================================================================================================================
def k_ratio(k):
    """K(k') / K(k) (complete elliptic integrals of the first kind, modulus k)."""
    k = min(max(k, 1e-15), 1 - 1e-15)
    return float(ellipk(1 - k * k) / ellipk(k * k))


def coplanar_pair_c_per_um(w_um, s_um, t_um, er):
    """Capacitance per um between a power line and ONE neighbouring ground line of an interdigitated P/G array
    (Hwang et al., Sec. 5.3.2): two half-planes (regions I and V, eq. 5.8) + the sidewall between the conductors
    (region III, eq. 5.9), in a homogeneous dielectric of relative permittivity er.
    w: line width, s: edge-to-edge space, t: thickness; the PMC walls sit at the line centres, p = w + s."""
    p = w_um + s_um
    k = math.cos(math.pi * w_um / (2.0 * p))
    c_halfplanes = 2 * EPS0 * k_ratio(k) / 2.0            # two regions, each eps0 K(k')/(2K(k)) per m
    c_side = EPS0 * t_um / s_um
    return er * (c_halfplanes + c_side) * 1e-6          # F per um


# =====================================================================================================================
# nTSV MOS capacitance: Bandyopadhyay et al. 2011
# =====================================================================================================================
@dataclass(frozen=True)
class MOSResult:
    c_F: float          # small-signal capacitance (series liner + Si) at the bias
    c_ox_F: float       # liner capacitance alone
    phi_s: float        # surface potential (V)
    v_fb: float         # flat-band voltage (V)
    v_t: float | None   # threshold voltage (V), surface potential = 2 phi_B
    region: str


def _shoot(phi_s, r1, Na, phit, phiB, mode):
    """Field at the Si-liner interface E0 = -dphi/dr(r1) such that phi -> 0 far away (cylindrical Poisson, eq. 8)."""
    if abs(phi_s) < 1e-9:
        return 0.0
    a = Q * Na / EPS_SI
    s = 1.0 if phi_s > 0 else -1.0
    ld = math.sqrt(EPS_SI * phit / (Q * Na))           # extrinsic Debye length
    x = phi_s / phit
    nr = (NI_CM3 * 1e6 / Na) ** 2 if mode == "lf" else 0.0
    F = math.sqrt(max(math.exp(-x) + x - 1 + nr * (math.exp(x) - x - 1), 1e-30))
    e1d = s * math.sqrt(2) * phit / ld * F            # planar field: lower bound for the cylinder
    wmax = 3 * math.sqrt(2 * EPS_SI * (abs(phi_s) + 3 * phit) / (Q * Na)) + 20 * ld
    span = (r1, r1 + wmax)

    def rhs(r, y):
        ph = np.clip(y[0] / phit, -60, 60)
        el = math.exp((y[0] - 2 * phiB) / phit) if mode == "lf" and y[0] - 2 * phiB < 60 * phit else (
            math.exp(60) if mode == "lf" else 0.0)
        return [y[1], -y[1] / r + a * (1 - math.exp(-ph) + el)]

    def outcome(E0):
        ev_cross = lambda r, y: y[0]
        ev_cross.terminal = True
        ev_turn = lambda r, y: y[1]
        ev_turn.terminal = True
        sol = solve_ivp(rhs, span, [phi_s, -E0], events=[ev_cross, ev_turn], rtol=1e-8, atol=1e-12 * max(abs(phi_s), 1e-3),
                        max_step=wmax / 400)
        if sol.t_events[0].size:
            return +1            # overshoot: E0 too large
        if sol.t_events[1].size:
            return -1            # turns back before reaching 0: E0 too small
        return 0
    lo, hi = abs(e1d) * 0.9, abs(e1d) * 1.2
    while outcome(s * hi) < 0:
        hi *= 1.5
    while outcome(s * lo) > 0:
        lo /= 1.5
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        o = outcome(s * mid)
        if o > 0:
            hi = mid
        else:
            lo = mid
        if hi / lo - 1 < 1e-7:
            break
    return s * math.sqrt(lo * hi)


@lru_cache(maxsize=256)
def tsv_mos_cap(r_metal_um, r_ox_um, length_um, v_bias, Na_cm3=1e16, phi_m=4.55, er_ox=3.9, T=300.0, mode="lf"):
    """MOS capacitance of a TSV (metal / liner / p-Si, substrate at 0 V) at TSV-to-substrate bias v_bias (Bandyopadhyay et al.).
    phi_m: work function of the fill (W ~4.55 eV, Cu 4.65, Al 4.1).  mode 'lf' low-frequency (PDN), 'dd' deep depletion."""
    phit = KB * T / Q
    Na = Na_cm3 * 1e6
    phiB = phit * math.log(Na_cm3 / NI_CM3)
    vfb = phi_m - CHI_SI - EG_SI / 2 - phiB                                      # eq. (3)
    r1 = r_ox_um * 1e-6
    L = length_um * 1e-6
    cox = 2 * math.pi * er_ox * EPS0 / math.log(r_ox_um / r_metal_um)           # eq. (2), per m

    def charge(ps):                                                             # eq. (9), per m
        return 2 * math.pi * r1 * EPS_SI * _shoot(ps, r1, Na, phit, phiB, mode)

    def vtsv(ps):                                                               # eq. (1)
        return charge(ps) / cox + vfb + ps
    lo, hi = -0.4, 2 * phiB + 0.25
    if vtsv(lo) > v_bias:
        lo = -0.8
    if vtsv(hi) < v_bias:
        hi = 2 * phiB + 0.45
    ps = brentq(lambda p: vtsv(p) - v_bias, lo, hi, xtol=1e-6)
    d = 2e-3
    cdep = (charge(ps + d) - charge(ps - d)) / (2 * d)                          # eqs. (10)-(11)
    c = 1.0 / (1.0 / cox + 1.0 / max(cdep, 1e-30))
    vt = vtsv(2 * phiB)
    region = "accumulation" if ps < 0 else ("depletion" if ps < 2 * phiB else "inversion")
    return MOSResult(c * L, cox * L, ps, vfb, vt, region)


def liner_cap(r_metal_um, r_ox_um, length_um, er_ox=3.9):
    """Oxide-only TSV capacitance (Satheesh & Salman eq. 6; Hwang et al. eq. 5.4)."""
    return 2 * math.pi * er_ox * EPS0 * length_um * 1e-6 / math.log(r_ox_um / r_metal_um)


def si_resistivity(Na_cm3):
    """p-Si resistivity from doping (hole mobility, Caughey-Thomas fit at 300 K)."""
    mu = 54.3 + (407 - 54.3) / (1 + (Na_cm3 / 2.35e17) ** 0.88)                # cm2/Vs
    return 1.0 / (Q * Na_cm3 * mu) * 1e-2                                        # ohm m


def tsv_pair_si(pitch_um, diam_um, length_um, rho_si):
    """Substrate C and R between two TSVs (Satheesh & Salman eqs. 7, 8): C_si = π ε_si H / acosh(P/W), R_si = ε_si ρ / C_si."""
    c = math.pi * EPS_SI * length_um * 1e-6 / math.acosh(max(pitch_um / diam_um, 1.0 + 1e-9))
    return c, EPS_SI * rho_si / c


@dataclass(frozen=True)
class TSVPair:
    """Coupling network between a Vdd and a Vss TSV: vdd -- C_a -- (C_si || R_si) -- C_b -- vss."""
    c_a: float
    c_b: float
    c_si: float
    r_si: float
    c_eq_lf: float          # low-frequency equivalent (R_si conducts): series of C_a and C_b
    note: str


@lru_cache(maxsize=256)
def slit_mos_cap(w_metal_um, l_metal_um, liner_nm, depth_um, v_bias, Na_cm3=1e16, phi_m=4.6, er_ox=3.9, T=300.0, mode="lf"):
    """MOS capacitance of a slit nTSV (metal / liner / p-Si, substrate at 0 V) at bias v_bias (F, totals).
    Liner: planar plates on the mid-liner perimeter P = 2(w + l) + 4 t (the liner is thin next to w and l).
    Si: the depletion region (~0.2-0.3 um at 1e16) is wider than the slit, so it sees the slit as a strip; the Si side is
    the cylindrical Poisson of Bandyopadhyay et al. (eq. 8) around the equivalent cylinder r_eq = (w_out + l_out) / 4
    (conformal-mapping radius of a strip), with the charge per length 2 pi r_eq eps_si E0 (eq. 9)."""
    phit = KB * T / Q
    Na = Na_cm3 * 1e6
    phiB = phit * math.log(Na_cm3 / NI_CM3)
    vfb = phi_m - CHI_SI - EG_SI / 2 - phiB
    t = liner_nm * 1e-3
    r1 = 0.25 * ((w_metal_um + 2 * t) + (l_metal_um + 2 * t)) * 1e-6
    L = depth_um * 1e-6
    cox = er_ox * EPS0 * (2 * (w_metal_um + l_metal_um) + 4 * t) / t           # per m of depth

    def charge(ps):                                                             # per m
        return 2 * math.pi * r1 * EPS_SI * _shoot(ps, r1, Na, phit, phiB, mode)

    def vg(ps):
        return charge(ps) / cox + vfb + ps
    lo, hi = -0.4, 2 * phiB + 0.25
    if vg(lo) > v_bias:
        lo = -0.8
    if vg(hi) < v_bias:
        hi = 2 * phiB + 0.45
    ps = brentq(lambda p: vg(p) - v_bias, lo, hi, xtol=1e-6)
    d = 2e-3
    cdep = (charge(ps + d) - charge(ps - d)) / (2 * d)
    c = 1.0 / (1.0 / cox + 1.0 / max(cdep, 1e-30))
    region = "accumulation" if ps < 0 else ("depletion" if ps < 2 * phiB else "inversion")
    return MOSResult(c * L, cox * L, ps, vfb, vg(2 * phiB), region)


def ntsv_pair(width_um, length_um, liner_nm, depth_um, pitch_um, vdd, env="si", Na_cm3=1e16, phi_m=4.6, share_a=1.0,
              share_b=1.0, er_ox=3.9, shape="slit"):
    """Vdd-Vss coupling of a pair of neighbouring nTSVs.
    shape 'slit' : width_um x length_um = the mean Mo cross-section of the slit (bspdn_tiles/ntsv.py, Slit.w_mean, l_mean);
                   planar MOS cap + Satheesh & Salman substrate network with the equivalent-cylinder diameter.
    shape 'round': width_um = outer radius (the earlier round nTSV, length_um ignored); cylindrical MOS cap.
    env 'si'    : the nTSV crosses thinned p-Si (config.toml ntsv.depth_um): MOS cap of each TSV (Vdd biased at vdd, Vss at 0 V
                  against the substrate at Vss) in series with the substrate C_si || R_si (Satheesh & Salman Fig. 4).
    env 'oxide' : the via sits in oxide (the GT2N ITF puts BV0 in BM1_diel, ER 3.9): two-wire capacitance π ε L / acosh(P/W).
    share_a / share_b: fraction of each TSV's MOS cap given to this pair (a TSV with 2 opposite-net neighbours gives 1/2 to each)."""
    if shape == "round":
        d_eq = 2 * width_um
    else:
        d_eq = 0.5 * ((width_um + 2 * liner_nm * 1e-3) + (length_um + 2 * liner_nm * 1e-3))
    if env == "oxide":
        c = math.pi * er_ox * EPS0 * depth_um * 1e-6 / math.acosh(max(pitch_um / d_eq, 1.0 + 1e-9))
        return TSVPair(float("inf"), float("inf"), c, 0.0, c, "oxide two-wire")
    if shape == "round":
        rm = width_um - liner_nm * 1e-3
        ma = tsv_mos_cap(rm, width_um, depth_um, vdd, Na_cm3, phi_m, er_ox)
        mb = tsv_mos_cap(rm, width_um, depth_um, 0.0, Na_cm3, phi_m, er_ox)
    else:
        ma = slit_mos_cap(width_um, length_um, liner_nm, depth_um, vdd, Na_cm3, phi_m, er_ox)
        mb = slit_mos_cap(width_um, length_um, liner_nm, depth_um, 0.0, Na_cm3, phi_m, er_ox)
    ca, cb = ma.c_F * share_a, mb.c_F * share_b
    csi, rsi = tsv_pair_si(pitch_um, d_eq, depth_um, si_resistivity(Na_cm3))
    return TSVPair(ca, cb, csi, rsi, ca * cb / (ca + cb), f"MOS ({shape}): Vdd {ma.region}, Vss {mb.region}")


R_DC_TIE = 1e12


def stamp_ntsv_pair(emit_r, emit_c, tag, na, nb, pair: TSVPair):
    """Write the pair network with the callbacks emit_r(name, a, b, R) and emit_c(name, a, b, C)."""
    if math.isinf(pair.c_a):
        emit_c(f"Ctt{tag}", na, nb, pair.c_si)
        return
    m1, m2 = f"sia{tag}", f"sib{tag}"
    emit_c(f"Cma{tag}", na, m1, pair.c_a)
    emit_c(f"Csi{tag}", m1, m2, pair.c_si)
    emit_r(f"Rsi{tag}", m1, m2, pair.r_si)
    emit_c(f"Cmb{tag}", m2, nb, pair.c_b)
    emit_r(f"Rdc{tag}", m2, nb, R_DC_TIE)       # DC path only, so the operating point exists (the role of SPICE's gmin)


if __name__ == "__main__":
    print("Liu BPR multiplier", bpc_fraction("BPR"))
    print("BPR-BPR (w 32 nm, s 112 nm, t 90 nm, ER 3.9):", coplanar_pair_c_per_um(0.032, 0.112, 0.090, 3.9) * 1e15, "fF/um")
    print("BM1 straps (w 224 nm, s 56 nm, t 112 nm):", coplanar_pair_c_per_um(0.224, 0.056, 0.112, 3.9) * 1e15, "fF/um")
    for v in (0.0, 0.7):
        m = tsv_mos_cap(0.045, 0.05, 0.5, v)
        print(f"nTSV r 50 nm, 0.5 um, bias {v} V: C {m.c_F*1e15:.4f} fF, Cox {m.c_ox_F*1e15:.4f} fF, {m.region}, VFB {m.v_fb:.3f}, VT {m.v_t:.3f}")
    for v in (0.0, 0.7):
        m = slit_mos_cap(0.0295, 0.4095, 5.0, 0.30, v)
        print(f"Mo slit 40 x 420 nm (mean 29.5 x 409.5), 0.30 um, bias {v} V: C {m.c_F*1e15:.4f} fF, Cox {m.c_ox_F*1e15:.4f} fF, {m.region}")
    p = ntsv_pair(0.0295, 0.4095, 5, 0.30, math.hypot(0.378, 0.144), 0.7, share_a=0.5, share_b=0.5)
    print(p)
