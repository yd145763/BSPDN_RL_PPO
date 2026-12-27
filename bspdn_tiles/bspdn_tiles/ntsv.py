"""
ntsv.py -- one slit nano-TSV: geometry, resistance, liner capacitance and fill conductivity, in one place.

Reference: P. Zhao et al. (imec / ASM), "Backside Power Delivery With Relaxed Overlay for Backside Patterning Using Extreme
Wafer Thinning and Molybdenum-Filled Slit Nano Through Silicon Vias", IEEE TED 71(12), 7963-7969, Dec. 2024 ("Zhao 2024").

What the paper gives and how it is used here (config.toml [ntsv]):
  * slit 40 x 420 nm, patterned from the front side on top of the BPR and self-aligned to it ("BPR-slit nTSV first"),
    long axis ALONG the BPR rail (x) and orthogonal to the first backside metal BSM1 (our BM1 straps along y) (Sec. II, Fig. 8).
    The length is tunable (abstract); it gives the BSM1-to-nTSV overlay margin (100 nm in the paper; Fig. 8, cut A).
  * etched ~300 nm below the BPR floor, through the 10/20 nm Si0.75Ge0.25 etch-stop layer; the Si is then removed down to
    the ESL, so the nTSV crosses ~0.3 um of thinned Si (Sec. II, Fig. 8)                       -> depth_um = 0.30
  * etch slope 87-89 deg, ~88 deg in the calibrated 3-D model (Sec. IV-B, Fig. 10b)              -> slope_deg = 88
  * SiO2 in-via liner, then BPR and nTSV filled together with barrier-free Mo (dual damascene) (Sec. II)
                                                                                                 -> barrier_nm = 0
    (the liner thickness is not given: liner_nm is an assumption)
  * Mo resistivity ~30 % below TiN/W, ~10-13 uOhm cm at 3800-4800 nm2 (TCR test, Fig. 9b)        -> size-effect model below
  * single Mo nTSV Kelvin resistance 5.3 ohm, tight distribution (Fig. 10a)                      -> calibrates the contact
The slit tapers with the slope in both directions: width w(z) = w_top - 2 z cot(slope), same for the length. w_top, l_top
are the Mo conductor at the BPR (wide) end; the SiO2 liner sits outside it. The narrow end lands on BSM1 (Mo / Ta / Cu).

    rho(w)     = rho_bulk (1 + C_size lambda / w)                       size effect of the narrow dimension (Mo lambda 11 nm)
    R_fill     = integral_0^H rho(w(z)) dz / (w(z) l(z))                 numerical, 200 slices
    R_contact  = rho_c / (w_bot l_bot)                                   rho_c calibrated: R_fill + R_contact = 5.3 ohm at
                                                                         the paper's 40 x 420 nm slit (contact_ohm_um2)
    C_liner    = eps_ox P_mid H / t_liner                                 planar plate, P_mid = 2 (w + l) + 4 t (mean slit)
    k_fill     = L0 T / rho(w_mean)                                       Wiedemann-Franz, as for every metal in keff.py
    d_eq       = (w_out + l_out) / 2                                      equivalent-cylinder diameter of the slit for the
                                                                         nTSV-to-nTSV coupling through Si (conformal-mapping
                                                                         radius of a thin strip is l/4; (w+l)/4 for a slit)
"""
from __future__ import annotations
import math
from dataclasses import dataclass

EPS0 = 8.854187817e-12
L0, T0K = 2.44e-8, 300.0


@dataclass(frozen=True)
class Slit:
    """One slit nTSV. Lengths in um. w along y (across the rail), l along x (along the rail)."""
    w: float                 # Mo width at the BPR end
    l: float                 # Mo length at the BPR end
    depth: float             # BPR floor -> BSM1
    slope_deg: float
    liner: float             # SiO2 liner (outside the Mo)
    barrier: float           # barrier inside the liner (0 for barrier-free Mo)

    @property
    def taper(self):         # shrink of w (and l) per side over the full depth
        return self.depth / math.tan(math.radians(self.slope_deg)) if self.slope_deg < 90 else 0.0

    @property
    def w_bot(self):
        return self.w - 2 * self.taper

    @property
    def l_bot(self):
        return self.l - 2 * self.taper

    @property
    def w_mean(self):
        return self.w - self.taper

    @property
    def l_mean(self):
        return self.l - self.taper

    @property
    def w_out(self):         # footprint of the slit at its widest (BPR end), liner + barrier included
        return self.w + 2 * (self.liner + self.barrier)

    @property
    def l_out(self):
        return self.l + 2 * (self.liner + self.barrier)

    @property
    def area(self):          # mean conductor cross-section (um2)
        return self.w_mean * self.l_mean

    @property
    def d_eq(self):
        return 0.5 * (self.w_out + self.l_out)

    @property
    def tag(self):
        return f"w{self.w * 1e3:.0f}L{self.l * 1e3:.0f}"

    def overlay_margin(self, bsm_width):
        """Margin (um) per side between the slit end (narrow, BSM1 side) and an orthogonal BSM1 strap of width bsm_width."""
        return 0.5 * (self.l_bot - bsm_width)


def slit(cfg, w_um, l_um):
    N = cfg.ntsv
    s = Slit(float(w_um), float(l_um), float(N.depth_um), float(N.slope_deg), N.liner_nm * 1e-3, N.barrier_nm * 1e-3)
    if s.w_bot - 2 * s.barrier <= 0:
        raise ValueError(f"slit {s.tag}: the {N.slope_deg} deg taper closes the slit before {N.depth_um} um "
                         f"(bottom width {s.w_bot * 1e3:.1f} nm)")
    return s


def rho(cfg, w_um):
    """Resistivity (ohm m) of the fill in a conductor whose narrow dimension is w_um (size effect, fit to Zhao 2024 Fig. 9b)."""
    N = cfg.ntsv
    return N.rho_bulk * (1.0 + N.size_coeff * N.mfp_nm * 1e-3 / max(w_um, 1e-6))


def r_fill(cfg, s: Slit, n=200):
    """Fill resistance (ohm) of the tapered slit, barrier counted as non-conducting."""
    b = s.barrier
    tot = 0.0
    dz = s.depth / n
    for i in range(n):
        f = (i + 0.5) / n
        w = s.w - 2 * s.taper * f - 2 * b
        l = s.l - 2 * s.taper * f - 2 * b
        tot += rho(cfg, w) * dz * 1e-6 / (w * l * 1e-12)
    return tot


def r_contact(cfg, s: Slit):
    """Landing at the narrow (backside) end on BSM1: specific contact resistance / bottom area (ohm)."""
    return cfg.ntsv.contact_ohm_um2 / ((s.w_bot - 2 * s.barrier) * (s.l_bot - 2 * s.barrier))


def resistance(cfg, s: Slit):
    rf, rc = r_fill(cfg, s), r_contact(cfg, s)
    return rf, rc, rf + rc


def calibrate_contact(cfg, w_um=0.040, l_um=0.420, r_meas=5.3):
    """rho_c (ohm um2) such that R_fill + R_contact = r_meas for the paper's slit (Zhao 2024 Fig. 10a: 5.3 ohm, Mo)."""
    s = slit(cfg, w_um, l_um)
    return (r_meas - r_fill(cfg, s)) * (s.w_bot - 2 * s.barrier) * (s.l_bot - 2 * s.barrier)


def c_liner(s: Slit, er_ox=3.9):
    """Oxide-only capacitance of the slit liner (F), planar plates on the mean perimeter."""
    if s.liner <= 0:
        return float("inf")
    p_mid = 2 * (s.w_mean + s.l_mean) + 8 * s.barrier + 4 * s.liner     # mid-liner perimeter
    return er_ox * EPS0 * p_mid * 1e-6 * s.depth * 1e-6 / (s.liner * 1e-6)


def k_fill(cfg, s: Slit):
    """Thermal conductivity of the fill (W/mK), Wiedemann-Franz at the mean width."""
    return L0 * T0K / rho(cfg, s.w_mean - 2 * s.barrier)


def describe(cfg, s: Slit):
    rf, rc, r = resistance(cfg, s)
    return (f"slit {s.w * 1e3:.0f} x {s.l * 1e3:.0f} nm (bottom {s.w_bot * 1e3:.1f} x {s.l_bot * 1e3:.1f} nm), "
            f"depth {s.depth * 1e3:.0f} nm, slope {s.slope_deg:g} deg, liner {s.liner * 1e3:g} nm: "
            f"rho {rho(cfg, s.w_mean) * 1e8:.1f} uOhm cm, R_fill {rf:.2f} + R_contact {rc:.2f} = {r:.2f} ohm, "
            f"C_liner {c_liner(s) * 1e15:.3f} fF, k_fill {k_fill(cfg, s):.0f} W/mK")
