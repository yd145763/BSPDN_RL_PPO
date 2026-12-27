"""Equivalent circuits of the four levels of the BSPDN model, as the code models them today:
   level 1 cell   (gt2n_pdk.CellModel)
   level 2 region (bspdn_hier.region_subckt)
   level 3 tile   (bspdn_tiles.tilenet.build_tile_netlist; + C_BSM / C_nTSV of bspdn_hier.build_tile)
   level 4 chip   (bspdn_tiles.domain.Domain: reduced tiles + global grid + bumps + package)
Usage: python draw_levels.py [outdir]   (needs matplotlib only)"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

out = sys.argv[1] if len(sys.argv) > 1 else "figs"
VDD, VSS, BS, CELL, WC, GR, NOTE, REG, TIL = ("#b33a2e", "#3b4a8c", "#52514e", "#2a78d6", "#1baf7a", "#8a6d1f", "#77756f",
                                             "#eb6834", "#6b4bb8")
LW = 1.4


# ------------------------------------------------------------------ symbols (between two points p -> q) -------------
def _frame(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = np.linalg.norm(q - p)
    u = (q - p) / L
    n = np.array([-u[1], u[0]])
    return p, q, L, u, n


def wire(ax, *pts, c="k", ls="-", lw=LW):
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=2)


def dot(ax, p, c="k", open_=False, r=0.13):
    ax.add_patch(Circle(p, r, fc="white" if open_ else c, ec=c, lw=1.2, zorder=6))


def lab(ax, p, q, text, side=1, c="k", off=0.55, fs=8.5, ha=None):
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2 + side * off * n
    if ha is None:
        ha = "center" if abs(n[0]) < 0.3 else ("left" if side * n[0] > 0 else "right")
    va = "center" if abs(n[1]) < 0.3 else ("bottom" if side * n[1] > 0 else "top")
    ax.text(m[0], m[1], text, color=c, fontsize=fs, ha=ha, va=va, zorder=7)


def res(ax, p, q, c="k", body=1.2, text=None, side=1, ls="-", fs=8.5):
    p, q, L, u, n = _frame(p, q)
    b = min(body, 0.8 * L)
    a0, a1 = p + u * (L - b) / 2, p + u * (L + b) / 2
    zz = [a0] + [a0 + u * b * (k + 0.5) / 6 + n * 0.22 * (1 if k % 2 == 0 else -1) for k in range(6)] + [a1]
    wire(ax, p, a0, c=c, ls=ls); wire(ax, *zz, c=c, ls=ls); wire(ax, a1, q, c=c, ls=ls)
    if text:
        lab(ax, p, q, text, side, c, fs=fs)


def cap(ax, p, q, c="k", text=None, side=1, ls="-", fs=8.5, w=0.42, gap=0.13):
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * gap, c=c, ls=ls); wire(ax, m + u * gap, q, c=c, ls=ls)
    for s in (-1, 1):
        a = m + s * u * gap
        wire(ax, a - n * w, a + n * w, c=c, lw=LW + 0.6)
    if text:
        lab(ax, p, q, text, side, c, off=0.65, fs=fs)


def ind(ax, p, q, c="k", body=1.2, text=None, side=1, fs=8.5):
    p, q, L, u, n = _frame(p, q)
    b = min(body, 0.8 * L)
    a0 = p + u * (L - b) / 2
    t = np.linspace(0, np.pi, 20)
    pts = [a0]
    for k in range(4):
        c0 = a0 + u * b * (k + 0.5) / 4
        r = b / 8
        pts += [c0 - u * r * np.cos(tt) + n * r * 1.3 * np.sin(tt) for tt in t]
    wire(ax, p, a0, c=c); wire(ax, *pts, c=c); wire(ax, pts[-1], q, c=c)
    if text:
        lab(ax, p, q, text, side, c, fs=fs)


def isrc(ax, p, q, c="k", text=None, side=1, fs=8.5, r=0.5):
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * r, c=c); wire(ax, m + u * r, q, c=c)
    ax.add_patch(Circle(m, r, fc="white", ec=c, lw=LW, zorder=4))
    ax.annotate("", xy=m + u * r * 0.65, xytext=m - u * r * 0.65, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2), zorder=5)
    if text:
        lab(ax, p, q, text, side, c, off=0.8, fs=fs)


def vsrc(ax, p, q, c="k", text=None, side=1, fs=8.5, r=0.5):
    """+ terminal at p."""
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * r, c=c); wire(ax, m + u * r, q, c=c)
    ax.add_patch(Circle(m, r, fc="white", ec=c, lw=LW, zorder=4))
    ax.text(*(m - u * r * 0.45), "+", ha="center", va="center", fontsize=9, color=c, zorder=5)
    ax.text(*(m + u * r * 0.45), "−", ha="center", va="center", fontsize=9, color=c, zorder=5)
    if text:
        lab(ax, p, q, text, side, c, off=0.8, fs=fs)


def gnd(ax, p, c="k"):
    x, y = p
    for k, w in enumerate((0.45, 0.3, 0.15)):
        wire(ax, (x - w, y - 0.15 * k), (x + w, y - 0.15 * k), c=c)


def box(ax, x, y, w, h, ec, text=None, ls="-", fc="none", fs=8.2, weight=None, tc=None, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc=fc, ec=ec, lw=1.3, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc or ec, weight=weight, zorder=z + 1)


def new(xlim, ylim, scale=0.42):
    fig, ax = plt.subplots(figsize=((xlim[1] - xlim[0]) * scale, (ylim[1] - ylim[0]) * scale))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def save(fig, ax, title, notes, fname, note_xy):
    ax.text(note_xy[0], note_xy[1] + 0.2, title, fontsize=12.5, weight="bold", va="bottom", ha="left") if False else None
    fig.suptitle(title, fontsize=12.5, weight="bold", x=0.02, ha="left")
    ax.text(*note_xy, notes, fontsize=8.0, color="#444", va="top", ha="left", linespacing=1.45)
    fig.savefig(f"{out}/{fname}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", fname)


# =====================================================================================================================
# Level 1: cell
# =====================================================================================================================
fig, ax = new((-14, 15), (-14.5, 9.5), 0.5)
wire(ax, (-5, 6), (3, 6), c=VDD); wire(ax, (-5, 0), (3, 0), c=VSS)
wire(ax, (3, 6), (7, 6), c=VDD, ls="--"); wire(ax, (3, 0), (7, 0), c=VSS, ls="--")
wire(ax, (0, 6), (0, 7.2), c=VDD); dot(ax, (0, 7.2), VDD, True)
ax.text(0, 7.6, "Vdd pin  (→ VBPR → Vdd BPR, region level)", ha="center", va="bottom", color=VDD, fontsize=9)
wire(ax, (0, 0), (0, -1.2), c=VSS); dot(ax, (0, -1.2), VSS, True)
ax.text(0, -1.6, "Vss pin  (→ VBPR → Vss BPR, region level)", ha="center", va="top", color=VSS, fontsize=9)
res(ax, (-3, 6), (-3, 3.6), CELL, text="R_esr 5.74 kΩ", side=1)
wire(ax, (-5, 3.6), (-1, 3.6), c=CELL); dot(ax, (-3, 3.6), CELL)
wire(ax, (-5, 6), (-3, 6), c=VDD)
cap(ax, (-5, 3.6), (-5, 0), CELL, text="C_dev\n0.679 fF", side=-1)
cap(ax, (-1, 3.6), (-1, 0), "#c2185b", text="C_g–BPR\n0.009 fF", side=1)
wire(ax, (-5, 6), (-5, 6))
isrc(ax, (3, 6), (3, 0), CELL, text="I(t) + I_leak", side=1)
cap(ax, (7, 6), (7, 0), NOTE, text="C_FS-rail\n(FSPDN only;\n0 in BSPDN)", side=1, ls="--")
for p in ((-3, 6), (3, 6), (-5, 0), (-1, 0), (3, 0)):
    dot(ax, p, CELL)
box(ax, -10.5, -0.6, 22.5, 7.2, CELL, ls="--")
ax.text(-10.2, 5.9, "cell model", color=CELL, fontsize=10, weight="bold", ha="left", va="top")
ax.text(-10.2, 4.9, "C_int = C_dev + C_g–BPR\n= 0.688 fF (nand2_x1)", color=CELL, fontsize=7.8, ha="left", va="top")
notes = ("Values: nand2_x1, GT2N w31_svt, tt, 0.7 V. C_int is one capacitor in the netlist; it is split here to show its parts.\n"
         "• C_dev: device capacitance of the idle cell. Per FET: half the gate-channel cap when ON + gate–S/D overlap and outer fringe\n"
         "   (BSIM-CMG CGSO/CGSL/CFS; this holds the large S/D-epi-to-gate facing area of nanosheets, Kim et al. TED 2022). Switch-level\n"
         "   solve per input state, Kron-reduced to one Vdd–Vss cap, scaled by k_cal = 1.103 to the Liberty pin caps.   [GT2N CDL, BSIM-CMG, Liberty]\n"
         "• C_g–BPR: gate coupling to the backside power connection on the source side (the CT/VBPR contact and the BPR under the gate).\n"
         "   Added per FET as f/(1−f) × its source-side overlap/fringe cap, f = 14.1 % (BPR); TSVM 19.4 %, BSC 7.4 % as options.\n"
         "   Liu et al., 'Modeling the Parasitic Capacitance of Nanosheet FETs With BSPDN', TED 2025.  It adds 1.4 % to C_int.\n"
         "• C_FS-rail: front-side Vdd/Vss rails next to the signal pins. Moving the rails to the BPR removes 1–2 % of Cpin (Kim et al. TED 2022;\n"
         "   up to 10 % with backside pins, 'Beyond Backside Power'). Only in an FSPDN reference cell (pdn = 'fspdn': +0.007 fF here).\n"
         "• R_esr: d(delay)/dC_load / ln 2 [Liberty].   I(t): internal energy + C_L·VDD, ≈1.4 fC per rise, 22 ps [Liberty].   I_leak 0.37 nA.\n"
         "Not modelled inside the cell: intra-cell M0/M1/contact wire R and C. The cell's VBPR vias belong to the region.")
save(fig, ax, "Level 1 — cell (gt2n_pdk.CellModel)", notes, "lvl1_cell.png", (-13.5, -3.2))

# =====================================================================================================================
# Level 2: region
# =====================================================================================================================
fig, ax = new((-9, 45), (-20, 18), 0.38)
YA, YB, YCT, YCB = 10.0, 0.0, 7.6, 2.4
XL, XR = 0.0, 36.0
nodes = [6.0, 15.0, 27.0]
cname = ["cell 1", "cell i", "cell M"]
for y, col in ((YA, VDD), (YB, VSS)):
    wire(ax, (XL, y), (XR, y), c=col)
    for a, b in ((XL, 6.0), (6.0, 15.0), (27.0, XR)):
        c0 = (a + b) / 2 + (0.0 if a else 0.0)
        res(ax, (c0 - 1.0, y), (c0 + 1.0, y), col)
    res(ax, (18.2, y), (20.0, y), col); res(ax, (22.2, y), (24.2, y), col)
    ax.add_patch(plt.Rectangle((20.0, y - 0.4), 2.0, 0.8, fc="white", ec="none", zorder=3))
    ax.text(21.0, y, "· · ·", ha="center", va="center", color=col, fontsize=12, zorder=4)
ax.text(10.5, YA + 0.7, "R_BPR = 24.3 Ω/µm · Δx\n(×2 if the rail is shared with the next row)", ha="center", va="bottom", color=VDD, fontsize=8.3)
ax.text(10.5, YB - 0.7, "R_BPR (Vss rail)", ha="center", va="top", color=VSS, fontsize=8.3)
for x, nm in ((XL, "L"), (XR, "R")):
    dot(ax, (x, YA), VDD, True); dot(ax, (x, YB), VSS, True)
    ha = "right" if nm == "L" else "left"
    dx = -0.4 if nm == "L" else 0.4
    ax.text(x + dx, YA, f"a{nm}\n(Vdd tap)", ha=ha, va="center", color=VDD, fontsize=9)
    ax.text(x + dx, YB, f"b{nm}\n(Vss tap)", ha=ha, va="center", color=VSS, fontsize=9)
for x in [XL] + nodes + [XR]:                       # wire cap lumped at every rail node
    cap(ax, (x, YA), (x, YB), WC)
    dot(ax, (x, YA), WC if x in (XL, XR) else "k"); dot(ax, (x, YB), WC if x in (XL, XR) else "k")
ax.text(XL + 0.6, (YA + YB) / 2 + 0.9, "C_BPR–BPR\n0.050 fF/µm", color=WC, fontsize=8.0, ha="left")
for i, x in enumerate(nodes):
    xc = x + 2.4
    wire(ax, (x, YA), (xc, YA), c=VDD); wire(ax, (x, YB), (xc, YB), c=VSS)
    res(ax, (xc, YA), (xc, YCT), "k", text="VBPR 32 Ω" if i == 0 else None, side=-1, fs=7.8)
    res(ax, (xc, YCB), (xc, YB), "k", text="VBPR 32 Ω" if i == 0 else None, side=-1, fs=7.8)
    dot(ax, (xc, YA)); dot(ax, (xc, YB))
    box(ax, xc - 1.35, YCB, 2.7, YCT - YCB, CELL, f"{cname[i]}\n\nlevel 1:\nR_esr–C_int\n‖ I(t)", fs=7.5, fc="#2a78d610")
box(ax, XL - 0.0, YB - 1.6, XR - XL, YA - YB + 3.9, REG, ls="--")
ax.text(XL + 1.0, YB - 1.9, ".subckt REG  aL aR bL bR   — one row of cells between two nTSV taps",
        color=REG, fontsize=9, va="top", weight="bold")
# context (grey, dashed): what the tile connects to the four ports -- one nTSV per tap, landing on the BSM strap of its column
for x in (XL, XR):
    sg = -1 if x == XL else 1
    xc = x + sg * 4.5
    for y0, y1, col in ((YA, YA + 5.0, VDD), (YB, YB - 5.0, VSS)):
        ym = y0 + (2.6 if y1 > y0 else -2.6)
        wire(ax, (x, y0), (x, ym), c=BS, ls="--")
        res(ax, (x, ym), (x, y1), BS, ls="--", text="R_nTSV" if x == XL else None, side=1 if x == XL else -1, fs=7.8)
        dot(ax, (x, y1), BS)
        wire(ax, (x, y1 - 1.2), (x, y1 + 1.2), c=BS, ls="--", lw=3.0)
        wire(ax, (x, y1), (xc, y1), c="#c2185b", ls="--")
    cap(ax, (xc, YA + 5.0), (xc, YB - 5.0), "#c2185b", ls="--")
ax.text(XL - 0.5, YA + 6.4, "Vdd nTSV → Vdd BSM strap of this TSV column\n(strap runs along y to the other rows)", color=BS, fontsize=7.8, ha="center", va="bottom")
ax.text(XL - 0.5, YB - 6.4, "Vss nTSV → Vss BSM strap", color=BS, fontsize=7.8, ha="center", va="top")
ax.text(XR + 0.5, YA + 6.4, "next region's aL\nshares this tap", color=BS, fontsize=7.8, ha="center", va="bottom")
ax.text(XL - 5.0, (YA + YB) / 2 + 1.6, "C_nTSV pair\n+ C_BSM–BSM\n(tile level)", color="#c2185b", fontsize=7.6, ha="right")
ax.text((XL + XR) / 2, YA + 5.0, "grey / pink dashed = not inside the .subckt: added by the tile (level 3) at the ports",
        color=BS, fontsize=8.0, ha="center", va="center", style="italic")
notes = ("• R_BPR: buried power rail, cut at every cell position. ITF RPSQ 0.7778 Ω/sq ÷ width 32 nm = 24.3 Ω/µm.          [GT2N ITF + tech LEF]\n"
         "• VBPR: one via per cell and rail, 32 Ω.                                                                                       [GT2N ITF VBPR RPV]\n"
         "• C_BPR–BPR: Vdd–Vss rail coupling, interdigitated power/ground lines by conformal mapping: ε[K(k′)/K(k) + t/s], k = cos(πw/2p),\n"
         "   w 32 nm, t 90 nm, s 112 nm, ER 3.9 (ITF BPR, BPR_diel) → 0.050 fF/µm per row. Lumped at each node over half of each neighbouring segment.\n"
         "   Hwang et al., 'Modeling of On-Chip Power Distribution Network', eqs. 5.8, 5.9, 5.11.  (Before: 0.042 fF/µm hand estimate.)\n"
         "• The BPR-to-device coupling (before: 0.024 fF/µm per rail) is now the C_g–BPR term inside each cell (Liu et al.), so it is not counted twice.\n"
         "• cells: the level-1 model at its real x position. bands = K lumps the cells into K nodes for the reduced model.\n"
         "Not modelled: rail coupling to M0 signal wires above the BOX, inductance.")
save(fig, ax, "Level 2 — region (SPICE .subckt, bspdn_hier.region_subckt)", notes, "lvl2_region.png", (-2.4, -9.5))

# =====================================================================================================================
# Level 3: tile
# =====================================================================================================================
fig, ax = new((-9, 56), (-32, 12), 0.33)
RY = {0: 0.0, 1: -7.0, 2: -14.0}
RCOL = {0: VDD, 1: VSS, 2: VDD}
TX = [0.0, 15.0, 30.0]
YG, YGS = 6.0, -21.0
for p, y in RY.items():
    wire(ax, (TX[0], y), (TX[-1], y), c=RCOL[p], lw=3.0)
    ax.text(TX[-1] + 1.8, y + 0.3, ["Vdd BPR rail 0", "Vss BPR rail 1 (shared)", "Vdd BPR rail 2"][p],
            color=RCOL[p], fontsize=8.3, va="bottom")
# regions
for r, (ya, yb) in enumerate(((RY[0], RY[1]), (RY[1], RY[2]))):
    for j in range(2):
        x0, x1 = TX[j] + 3.0, TX[j + 1] - 3.0
        box(ax, x0, yb + 1.5, x1 - x0, ya - yb - 3.0, REG, f"REG {r},{j}\nlevel-2 .subckt", fs=8, fc="#eb683414")
        for (xa, ya_), (xb, yb_) in (((TX[j] + 0.2, ya), (x0, ya - 1.5)), ((TX[j + 1] - 0.2, ya), (x1, ya - 1.5)),
                                     ((TX[j] + 0.2, yb), (x0, yb + 1.5)), ((TX[j + 1] - 0.2, yb), (x1, yb + 1.5))):
            wire(ax, (xa, ya_), (xb, yb_), c=REG, lw=0.9)
for j, x in enumerate(TX):
    xv, xs = x - 1.6, x + 1.6
    for p in (0, 2):                                   # Vdd nTSVs
        y = RY[p]
        res(ax, (x, y), (x, y + 2.0), "k", body=1.0)
        wire(ax, (x, y + 2.0), (xv, y + 2.0), c=BS)
        dot(ax, (x, y), VDD)
    res(ax, (xv, RY[2] + 2.0), (xv, RY[0] + 2.0), BS, body=1.2) if False else None
    wire(ax, (xv, RY[2] + 2.0), (xv, -9.0), c=BS); res(ax, (xv, -9.0), (xv, -11.2), BS); wire(ax, (xv, -9.0), (xv, -8.4), c=BS)
    wire(ax, (xv, -8.4), (xv, RY[0] + 2.0), c=BS)
    res(ax, (xv, -2.0), (xv, -4.8), BS) if False else None
    res(ax, (xv, RY[0] + 2.0), (xv, YG), GR, body=1.2)
    dot(ax, (xv, RY[0] + 2.0), BS); dot(ax, (xv, RY[2] + 2.0), BS); dot(ax, (xv, YG), GR)
    # Vss
    y = RY[1]
    res(ax, (x, y), (x, y - 2.0), "k", body=1.0)
    dot(ax, (x, y), VSS)
    wire(ax, (x, y - 2.0), (xs, y - 2.0), c=BS)
    wire(ax, (xs, y - 2.0), (xs, -17.0), c=BS)
    ax.text(xs + 0.25, -16.2, "↓ next\nVss rail", fontsize=6.5, color=BS, va="center") if j == 0 else None
    res(ax, (xs, -17.0), (xs, YGS), GR, body=1.2)
    dot(ax, (xs, y - 2.0), BS); dot(ax, (xs, -17.0), BS); dot(ax, (xs, YGS), GR)
ax.text(TX[0] + 0.3, RY[0] + 1.0, "R_nTSV", fontsize=7.8, va="center")
ax.text(TX[0] - 1.9, -10.1, "R_BSM", fontsize=7.8, color=BS, ha="right", va="center")
ax.text(TX[0] - 1.9, (RY[0] + 2 + YG) / 2, "R_via\nBV1–3", fontsize=7.8, color=GR, ha="right", va="center")
ax.text(TX[0] + 1.8, (-17 + YGS) / 2, "R_via", fontsize=7.8, color=GR, ha="left", va="center")
# global BM4 straps + BRDL + bump
for yg, col, nm in ((YG, VDD, "Vdd"), (YGS, VSS, "Vss")):
    off = -1.6 if nm == "Vdd" else 1.6
    pts = [TX[0] - 6.0] + [x + off for x in TX] + [TX[-1] + 8.0]
    for k in range(len(pts) - 1):
        res(ax, (pts[k], yg), (pts[k + 1], yg), GR, text=("R_BM4 0.16 Ω/µm" if k == 1 else None), side=1 if nm == "Vdd" else -1)
    dot(ax, (pts[0], yg), col, True); dot(ax, (pts[-1], yg), col, True)
    ax.text(pts[0] - 0.4, yg, f"tile port\n({nm} grid,\nshared with\nleft tile)", color=col, fontsize=8, ha="right", va="center")
    ax.text(pts[-1] + 0.4, yg, f"tile port\n({nm}, right\ntile)", color=col, fontsize=8, ha="left", va="center")
    xb = TX[-1] + 4.0
    sgn = 1 if nm == "Vdd" else -1
    dot(ax, (xb, yg), GR)
    res(ax, (xb, yg), (xb, yg + sgn * 3.0), GR, text="BV4 0.01 Ω", side=-1, fs=7.8)
    res(ax, (xb, yg + sgn * 3.0), (xb + 5.0, yg + sgn * 3.0), GR, text="R_BRDL", side=sgn, fs=7.8)
    dot(ax, (xb + 5.0, yg + sgn * 3.0), col, True)
    ax.text(xb + 5.4, yg + sgn * 3.0, f"bump port\n({nm})", color=col, fontsize=8, ha="left", va="center")
ax.text(TX[0] - 6.0, YG + 4.0, "global backside grid: BM4 straps along x, BRDL along y (Vdd shown on top, Vss below)", color=GR, fontsize=8.8,
        weight="bold")
# BSM-to-BSM coupling (column 1)
cap(ax, (TX[1] - 1.6, -11.7), (TX[1] + 1.6, -11.7), "#c2185b")
dot(ax, (TX[1] - 1.6, -11.7), "#c2185b"); dot(ax, (TX[1] + 1.6, -11.7), "#c2185b")
ax.text(TX[1] + 2.0, -11.2, "C_BSM–BSM", color="#c2185b", fontsize=7.8, ha="left", va="bottom")
# global grid coupling
XGC = TX[0] - 5.6
dot(ax, (XGC, YG), GR); dot(ax, (XGC, YGS), GR)
cap(ax, (XGC, YG), (XGC, YGS), "#c2185b")
ax.text(XGC - 0.5, (YG + YGS) / 2, "C_grid\n(BM4–BM4,\nBRDL–BRDL)", color="#c2185b", fontsize=7.5, ha="right", va="center")
# nTSV pair network (inset)
IX, IY = 46.0, -2.5
ax.text(IX - 1.0, IY + 1.6, "nTSV pair network (each Vdd nTSV ↔ its two Vss neighbours,\nrails p ± 1, same column; each nTSV gives half of its C_MOS to each pair)",
        fontsize=7.6, color="#c2185b", va="bottom")
dot(ax, (IX, IY), VDD, True); ax.text(IX - 0.4, IY, "Vdd nTSV\n(tap p, j)", fontsize=7.5, color=VDD, ha="right", va="center")
cap(ax, (IX, IY), (IX, IY - 3.0), "#c2185b", text="½ C_MOS,Vdd 0.37 fF\n(0.7 V: inversion)", side=-1, fs=7.4)
wire(ax, (IX - 1.6, IY - 3.0), (IX + 1.6, IY - 3.0), c="#c2185b")
cap(ax, (IX - 1.6, IY - 3.0), (IX - 1.6, IY - 6.0), "#c2185b")
res(ax, (IX + 1.6, IY - 3.0), (IX + 1.6, IY - 6.0), "#c2185b")
ax.text(IX - 2.3, IY - 4.5, "C_si 0.09 fF", color="#c2185b", fontsize=7.4, ha="right", va="center")
ax.text(IX + 2.3, IY - 4.5, "R_si 18.7 kΩ", color="#c2185b", fontsize=7.4, ha="left", va="center")
wire(ax, (IX - 1.6, IY - 6.0), (IX + 1.6, IY - 6.0), c="#c2185b")
cap(ax, (IX, IY - 6.0), (IX, IY - 9.0), "#c2185b", text="½ C_MOS,Vss 0.09 fF\n(0 V: depletion)", side=-1, fs=7.4)
dot(ax, (IX, IY - 9.0), VSS, True); ax.text(IX - 0.4, IY - 9.0, "Vss nTSV\n(tap p±1, j)", fontsize=7.5, color=VSS, ha="right", va="center")
notes = ("Shown: 2 rows × 2 regions, 3 TSV columns; the real tile repeats this along x (nTSV pitch 12.6 / 25.2 / 50.4 µm) and y. Values for r = 50 nm nTSVs.\n"
         "R: R_nTSV = fill ρ·depth/(π r_c²) + BV0-type landing = 17.1 Ω (r 50 nm) / 3.57 Ω (r 100 nm) [config.toml + ITF BV0]; R_BSM BM1 1.87 Ω/µm, R_via BV1–3 ×4 3.3 Ω,\n"
         "   BV4 ×16 0.01 Ω, BM4 0.16 Ω/µm, BRDL 0.003 Ω/µm [GT2N ITF, widths / via counts assumed].\n"
         "C (pink = added from the papers):\n"
         "• C_MOS: metal / 5 nm liner / depleted p-Si (1e16 cm⁻³, W fill), cylindrical Poisson solved numerically, low-frequency C–V. Bandyopadhyay, Han,\n"
         "   Swaminathan, TCPMT 2011. Vdd nTSV at 0.7 V is in inversion (0.75 fF of 1.03 fF liner), Vss nTSV at 0 V in depletion (0.19 fF). Using it for nano-TSVs is our extension.\n"
         "• C_si ∥ R_si: substrate between the two nTSVs, C_si = π ε_si H / acosh(P/W), R_si = ε_si ρ_si / C_si, P = 0.315 µm (stagger, row). Satheesh & Salman,\n"
         "   GLSVLSI 2013, Fig. 4, eqs. 6–8 (their C_tsv replaced by C_MOS). Low-frequency equivalent per pair ≈ 0.075 fF.  (Before: one 0.01 fF estimate.)\n"
         "   ntsv_env = 'oxide' instead uses the two-wire C in oxide: the GT2N ITF itself puts BV0 in BM1_diel (ER 3.9), not in Si.\n"
         "• C_BSM–BSM: Vdd and Vss BM1 straps of a column, w 0.224 µm, gap 0.056 µm, t 0.112 µm, ER 3.9 → 0.125 fF/µm (Hwang et al., eqs. 5.8, 5.9, 5.11).\n"
         "• C_grid: neighbouring opposite-net BM4 straps (0.011 fF/µm) and BRDL straps (0.016 fF/µm), same model; half at each strap end.\n"
         "Not modelled: crossover caps between layers (BPR–BM1, BM4–BRDL), Si substrate tie resistance, inductance on the die.")
save(fig, ax, "Level 3 — tile (bspdn_tiles.tilenet: regions + nTSVs + BSM + global grid)", notes, "lvl3_tile.png", (-8.5, -24.5))

# =====================================================================================================================
# Level 4: chip (domain)
# =====================================================================================================================
fig, ax = new((-6, 52), (-21, 17), 0.33)
TXS = [0.0, 12.0, 24.0]
TW, TH = 9.0, 8.0
YPD, YPS = 14.5, -6.5
for k, x in enumerate(TXS):
    box(ax, x, 0, TW, TH, TIL, None, fc="#6b4bb810")
    ax.text(x + TW / 2, TH - 0.5, f"tile (i, {k})", ha="center", va="top", fontsize=8.8, color=TIL, weight="bold")
    ax.text(x + TW / 2, 4.0, "reduced level-3 model\nper net:\nG_red·v_p = J·I_cell(t)\n+ C_tile (rank-1):\ncells + BPR + BSM\n+ grid + nTSV", ha="center", va="center",
            fontsize=7.3, color="#333")
    nxt = TXS[k + 1] if k < len(TXS) - 1 else x + TW + 2.0
    for yy, col in ((5.8, VDD), (2.2, VSS)):
        wire(ax, (x + TW, yy), (nxt, yy), c=col)
        dot(ax, ((x + TW + nxt) / 2, yy) if k < len(TXS) - 1 else (nxt, yy), col)
    xb = x + 3.0
    res(ax, (xb, TH), (xb, TH + 3.0), VDD, text="R_bump 0.03 Ω" if k == 0 else None, side=1, fs=7.8)
    ind(ax, (xb, TH + 3.0), (xb, YPD), VDD, text="L_bump 20 pH" if k == 0 else None, side=1, fs=7.8)
    dot(ax, (xb, YPD), VDD)
    xb2 = x + 6.0
    res(ax, (xb2, 0), (xb2, -3.0), VSS, text="R_bump" if k == 0 else None, side=-1, fs=7.8)
    ind(ax, (xb2, -3.0), (xb2, YPS), VSS, text="L_bump" if k == 0 else None, side=-1, fs=7.8)
    dot(ax, (xb2, YPS), VSS)
ax.text(TXS[-1] + TW + 2.4, 5.8, "· · ·  more tiles\n(n × n)", fontsize=8, color=VDD, va="center")
ax.text(TXS[-1] + TW + 2.4, 2.2, "· · ·", fontsize=8, color=VSS, va="center")
ax.text(TXS[0] - 0.3, 5.8, "Vdd grid\nports", fontsize=7.5, color=VDD, ha="right", va="center")
ax.text(TXS[0] - 0.3, 2.2, "Vss grid\nports", fontsize=7.5, color=VSS, ha="right", va="center")
ax.text(TXS[0], YPD + 0.6, "Vdd bumps of every tile → package Vdd node", fontsize=8, color=VDD, va="bottom")
ax.text(TXS[0], YPS - 0.6, "Vss bumps of every tile → package Vss node", fontsize=8, color=VSS, va="top")
XP = 40.0
wire(ax, (TXS[0] + 3.0, YPD), (XP, YPD), c=VDD); wire(ax, (TXS[0] + 6.0, YPS), (XP, YPS), c=VSS)
dot(ax, (XP, YPD), VDD); dot(ax, (XP, YPS), VSS)
ax.text(XP, YPD - 0.4, "pkg_vdd", color=VDD, fontsize=8.5, ha="center", va="top")
ax.text(XP, YPS + 0.4, "pkg_vss", color=VSS, fontsize=8.5, ha="center", va="bottom")
res(ax, (XP, YPD), (XP + 4, YPD), VDD, text="R_pkg 0.5 mΩ", side=1, fs=7.8)
ind(ax, (XP + 4, YPD), (XP + 8, YPD), VDD, text="L_pkg 20 pH", side=1, fs=7.8)
vsrc(ax, (XP + 8, YPD), (XP + 8, YPD - 4.0), "k", text="VDD 0.7 V", side=-1)
gnd(ax, (XP + 8, YPD - 4.0))
res(ax, (XP, YPS), (XP + 4, YPS), VSS, text="R_pkg", side=-1, fs=7.8)
ind(ax, (XP + 4, YPS), (XP + 8, YPS), VSS, text="L_pkg", side=-1, fs=7.8)
wire(ax, (XP + 8, YPS), (XP + 8, YPS - 1.2)); gnd(ax, (XP + 8, YPS - 1.2))
XC = XP - 2.5
res(ax, (XC, YPD), (XC, 7.0), NOTE, text="R_c_pkg", side=1, ls="--", fs=7.8)
cap(ax, (XC, 7.0), (XC, YPS), NOTE, text="C_pkg\n(0 = off,\ndefault)", side=1, ls="--", fs=7.8)
dot(ax, (XC, YPD), VDD); dot(ax, (XC, YPS), VSS)
notes = ("bspdn_tiles.domain: n × n tiles (10 × 10, 1.008 mm core). Neighbouring tiles share the global-grid port nodes on their common edge.\n"
         "• Tile: the level-3 network Kron-reduced onto its ports (grid strap ends + bumps): conductance G_red, Norton load J·I_cell, and one rank-1\n"
         "   capacitance C_tile that now holds every level-1 to level-3 capacitance. For P12.60_r100: C_tile 358.8 pF = cells 354.5 (of which gate–BPR 4.8)\n"
         "   + BPR–BPR 3.5 + nTSV pairs 0.68 + BSM–BSM 0.10 + grid 0.02 pF (before: 356.1 pF). Static drop exact; dynamic inside a tile quasi-static.\n"
         "• The grid caps sit inside each tile's C_tile; the strap pair across a tile edge is shared half/half by the two tiles.\n"
         "• Bump: R_bump 0.03 Ω, L_bump 20 pH each; package: R_pkg 0.5 mΩ, L_pkg 20 pH per net; C_pkg off.        [config.toml, all ASSUMPTION]\n"
         "Not modelled: package-plane / board capacitance and VRM, on-die decap cells, grid inductance, large TSVs (3D stacking), C4 / interposer parasitics.")
save(fig, ax, "Level 4 — chip (bspdn_tiles.domain: tiles + global grid + bumps + package)", notes, "lvl4_chip.png", (-5.5, -10.5))
