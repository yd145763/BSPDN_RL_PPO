"""The package stack used by the thermal models (FEM and RC), bottom to top, with every value and its source.

Lengths in um, k in W/mK.  kz = through-plane, kxy = in-plane.  'half' = half-width of the layer footprint (centred on the die).
Source tags: [P] Xie/Lyu/Wei ITherm 2024, [LF] Lau & Fan 2025 Ch.4, [LC] Lau & Chiang 2026, [L] Lau lidless example,
[SH] Swaminathan & Han Tab. 5.1, [I] Oprins et al. (imec) ITherm 2022, [cfg] bspdn_tiles/config.toml, [ITF] GT2N ITF,
[uc] unit-cell solve of keff.py, est. = estimate (not in the references).
"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIE_HALF = 504.0            # 10 x 100.8 um tiles [cfg]
INT_HALF = 1000.0           # interposer 2 x 2 mm (est.)
SUB_HALF = 2000.0           # organic substrate 4 x 4 mm (est.)
LEG_IN = 1600.0             # lid foot ring 1.6..2.0 mm from the centre, 0.4 mm wide (est.)
SINK_HALF = 3000.0          # heat-sink base 6 x 6 mm (est.)
T_AMB = 25.0                # ambient / coolant, C (est.)
R_CA = 0.3                  # K/W heat sink [LF], [LC]
H_BOARD = 10.0              # W/m2K [L]
R_EXT = 20.0                # K/W [P]
K_AIR = 0.026               # cavity air (est.)
K_ADH = 1.5                 # lid adhesive (est.)


def load_keff():
    return json.load(open(os.path.join(HERE, "out", "keff.json")))


def build(variant="lidded", beol="itf", template_pitch="P12.60", ntsv="P12.60_w40L420"):
    """variant: 'lidded' | 'lidless'.  beol: 'itf' (GT2N, 2.4 um) or 'purdue' (10 um [P], same k)."""
    ke = load_keff()
    L = []
    def add(name, t, kz, kxy, half, src, n=1, outside="air", role=None):
        L.append(dict(name=name, t=float(t), kz=float(kz), kxy=float(kxy), half=float(half), src=src, n=n, outside=outside, role=role))
    bt = ke["logic_beol"]["t_um"] if beol == "itf" else 10.0
    add("Organic substrate", 500, 1.0, 30.0, SUB_HALF, "t [P]; kz 1, kxy 30 (est.)", n=4, role="substrate")
    add("C4 bumps + underfill", 50, ke["c4"]["kz"], ke["c4"]["kxy"], INT_HALF, "t [P]; k [uc] from C4 60 / UF 4.3 [SH]", n=2, outside="adhesive")
    add("Si interposer (IVR)", 100, 110, 110, INT_HALF, "t [P]; Si 110 [SH]", n=3)
    add("Interposer BEOL", 10, 2.0, 64.0, INT_HALF, "t [P]; kz 2, kxy 64 (est.)", n=1)
    add("Micro-bumps + underfill", 15, ke["ubump"]["kz"], ke["ubump"]["kxy"], DIE_HALF, "t [P]; k [uc], bump 60 / UF 4.3 [SH]", n=2, role="ubump")
    b = ke["bsm"][template_pitch]
    add("Backside metal BM1-BRDL", b["t_um"], b["kz"], b["kxy"], DIE_HALF, "t [ITF]; k [uc]", role="bsm")
    s = ke["tsi_ntsv"][ntsv]
    add("Thinned Si + nTSV", s.get("t_um", 0.30), s["kz"], s["kxy"], DIE_HALF,
        "t [cfg] (slit nTSV depth, Zhao et al. TED 2024); Si 0.5 x 110 [I][SH]; k [uc], Mo slits", role="tsi")
    f = ke["feol_bpr"]
    add("Logic FEOL + BPR", f["t_um"], f["kz"], f["kxy"], DIE_HALF, "t [ITF]; k [uc]", role="feol")
    lb = ke["logic_beol"]
    add("Logic BEOL", bt, lb["kz"], lb["kxy"], DIE_HALF, ("t [ITF]" if beol == "itf" else "t [P]") + "; k [uc]", n=2)
    h = ke["hybrid_bond"]
    add("Cu hybrid bond", 1.0, h["kz"], h["kxy"], DIE_HALF, "t est.; k [uc] (SoIC 1x [LC])")
    add("Memory BEOL", bt, lb["kz"], lb["kxy"], DIE_HALF, "= logic BEOL (est.)", n=2)
    m = ke["memory_feol"]
    add("Memory FEOL", m["t_um"], m["kz"], m["kxy"], DIE_HALF, "k [uc], no BPR (est.)", role="mfeol")
    add("Memory Si", 100, 110, 110, DIE_HALF, "t est.; Si 110 [SH]", n=3)
    if variant == "lidded":
        add("TIM1", 50, 3.5, 3.5, DIE_HALF, "t est.; k 3.5 [LF]", n=2, outside="air")
        add("Cu lid", 2000, 400, 400, SUB_HALF, "t 2 mm [LF][LC]; Cu 400 [SH]", n=4)
        add("TIM2", 100, 3.7, 3.7, SUB_HALF, "100 um, 3.7 [LC]", n=1)
    else:
        add("TIM", 50, 1.0, 1.0, DIE_HALF, "50 um, k 1 [L]", n=2, outside="air")
    add("Heat-sink base (Al)", 2000, 200, 200, SINK_HALF, "2 mm Al 200 (est.); R_ca 0.3 K/W on top [LF][LC]", n=4, role="sink")
    z = 0.0
    for l in L:
        l["z0"] = z; z += l["t"]; l["z1"] = z
    return L


def lid_leg(x, y):
    """True where the lid foot ring is (lidded only), any height between the substrate and the lid."""
    ax, ay = np.abs(x), np.abs(y)
    return (np.maximum(ax, ay) >= LEG_IN) & (np.maximum(ax, ay) <= SUB_HALF)
