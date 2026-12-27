"""
templates.py -- the nTSV templates (pitch x slit size) and the electrical values of one slit nTSV.

nTSV model (bspdn_tiles/ntsv.py; Zhao et al., IEEE TED 2024): a Mo-filled slit, w (across the rail, y) x l (along the rail,
x) at the BPR end, tapered with the etch slope down to the BSM1 landing, SiO2 liner outside, no barrier:
    R_fill     = integral rho(w(z)) dz / (w(z) l(z))        size-effect Mo resistivity
    R_contact  = rho_c / (w_bot l_bot)                       backside landing, calibrated to the measured 5.3 ohm
    R_tsv      = R_fill + R_contact
    C_liner    = eps_ox P_mid depth / t_liner                (reported; the MOS + Si coupling is in parasitics.py)
Placement inside a tile: TSV columns at x_c = (j + 1/2) P, j = 0 .. T/P - 1.  Every Vdd rail has a Vdd slit at x_c - s/2,
every Vss rail a Vss slit at x_c + s/2.  The slits lie along the rails; the opposite-net BM1 strap (width W_b, along y) must
clear the slit end:
    s = max(l_out / 2 + W_b / 2 + bsm_space, W_b + bsm_space)
Keep-out: the slit footprint (incl. liner) grown by koz_margin on every side, a rectangle koz_x x koz_y (half-widths).
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from . import ntsv as nt

EPS0 = 8.854187817e-12


@dataclass(frozen=True)
class Template:
    idx: int
    name: str
    pitch: float           # um, along the rail (x)
    width: float           # um, slit Mo width across the rail (y), BPR end
    length: float          # um, slit Mo length along the rail (x), BPR end
    r_fill: float
    r_land: float          # backside landing (contact) resistance
    r_tsv: float           # ohm, one nTSV incl. landing
    c_liner: float         # F
    koz_x: float           # um, keep-out half-width along x from the slit centre
    koz_y: float           # um, keep-out half-width along y from the slit centre
    stagger: float         # um, x offset between the Vdd and the Vss nTSV of a column
    cost_weight: float     # relative cost of one nTSV of this size
    slit: nt.Slit = None   # full geometry (taper, liner, ...)

    @property
    def size(self):
        return (self.width, self.length)

    @property
    def area(self):        # mean conductor cross-section, um2
        return self.slit.area

    @property
    def koz(self):         # largest keep-out half-width (um); kept for plots and margins
        return max(self.koz_x, self.koz_y)

    @property
    def label(self):
        return f"P{self.pitch:g} {self.width * 1e3:.0f}x{self.length * 1e3:.0f}nm"


def template_name(pitch, w_um, l_um):
    return f"P{pitch:.2f}_w{w_um * 1e3:.0f}L{l_um * 1e3:.0f}"


def slit_sizes(cfg):
    """All (w, l) of the config in um, small -> large cross-section."""
    N = cfg.ntsv
    return sorted(((w * 1e-3, l * 1e-3) for w in N.slit_widths_nm for l in N.slit_lengths_nm), key=lambda q: (q[0] * q[1], q))


def ntsv_rc(cfg, pdk, w, l):
    s = nt.slit(cfg, w, l)
    r_fill, r_land, _ = nt.resistance(cfg, s)
    return r_fill, r_land, nt.c_liner(s), s


def make_template(cfg, idx, P, w, l, a_min=None):
    """One template (pitch P um, slit w x l um).  Usable on its own, e.g. by an RL agent that picks pitch and size per tile."""
    rf, rl, c, s = ntsv_rc(cfg, None, w, l)
    m = cfg.ntsv.koz_margin_um
    st = max(0.5 * s.l_out + 0.5 * cfg.bsm.width_um + cfg.bsm.space_um, cfg.bsm.width_um + cfg.bsm.space_um)
    a_min = a_min or s.area
    wt = (s.area / a_min) ** cfg.cost.w_tsv_size
    if getattr(cfg.ntsv, "koz", "rect") == "none":     # slit below the BPR trench (nTSV-first): no placement blockage
        kx = ky = 0.0
    else:
        kx, ky = 0.5 * s.l_out + m, 0.5 * s.w_out + m
    return Template(idx, template_name(P, w, l), P, w, l, rf, rl, rf + rl, c, kx, ky, st, wt, s)


def make_templates(cfg, pdk, der):
    """len(pitches) x len(slit sizes) templates, ordered dense -> sparse, small -> large slit."""
    out = []
    sizes = slit_sizes(cfg)
    a_min = min(nt.slit(cfg, w, l).area for w, l in sizes)
    for P in sorted(der.pitches):
        for w, l in sizes:
            out.append(make_template(cfg, len(out), P, w, l, a_min))
    return out


def check_template(t, der, cfg):
    """Physical sanity checks.  Returns a list of warnings (empty = fine)."""
    out = []
    h = der.row_h
    s = t.slit
    sp = cfg.ntsv.min_space_um
    # neighbouring rails are h apart in y: the slits (and their liners) must not touch
    if h - s.w_out < sp - 1e-12:
        out.append(f"{t.name}: slits of neighbouring rails are {(h - s.w_out) * 1e3:.0f} nm apart (< {sp * 1e3:.0f} nm)")
    # same rail: slits of consecutive columns
    if t.pitch - s.l_out < sp - 1e-12:
        out.append(f"{t.name}: slits along a rail overlap (pitch {t.pitch} um < slit length)")
    # the opposite-net BM1 strap must clear the slit end
    gap = t.stagger - 0.5 * s.l_out - 0.5 * cfg.bsm.width_um
    if gap < cfg.bsm.space_um - 1e-12:
        out.append(f"{t.name}: opposite-net BM1 strap is {gap * 1e3:.0f} nm from the slit end (< BM1 space)")
    # backside overlay margin (Zhao 2024: 100 nm designed, < 70 nm measured without HOCPE)
    om = s.overlay_margin(cfg.bsm.width_um)
    if om * 1e3 < cfg.ntsv.overlay_min_nm:
        out.append(f"{t.name}: BM1 overlay margin {om * 1e3:.0f} nm < {cfg.ntsv.overlay_min_nm:g} nm")
    if t.koz_x > 0 and t.pitch < 4 * t.koz_x:
        out.append(f"{t.name}: pitch {t.pitch} um is less than 4 x KOZ half-length; most cells are blocked")
    if cfg.bsm.direction == "x":
        out.append(f"{t.name}: BSM along x is parallel to the slits; the paper's slit assumes BM1 orthogonal to the rail")
    if cfg.bsm.direction == "x" and cfg.bsm.width_um + cfg.bsm.space_um > h + 1e-12:
        out.append(f"BSM along x: width + space {cfg.bsm.width_um + cfg.bsm.space_um:.3f} um > rail pitch {h} um")
    return out


def thermal_geom(cfg, t, g):
    """What the thermal region sub-model (bspdn_thermal/submodel.region_level) needs about a template and its tile."""
    s = t.slit
    return dict(xc=list(map(float, g.xc)), stagger=float(t.stagger), w=float(t.width), l=float(t.length),
                w_mean=float(s.w_mean), l_mean=float(s.l_mean), liner=float(s.liner), barrier=float(s.barrier),
                depth=float(s.depth), k_fill=float(nt.k_fill(cfg, s)),
                vdd_rails=list(map(int, g.rails("vdd"))), vss_rails=list(map(int, g.rails("vss"))))
