"""Large-text circuit schematics of the four BSPDN levels (cell, region, tile, chip), for slides and papers.
Same circuits as draw_levels.py, but with the current nTSV model (rectangular Mo slit nTSV, Zhao et al. TED 2024,
bspdn_tiles/config.toml [ntsv]): every label is short and as large as the drawing allows; the long notes are left out.
Usage: python draw_levels_large.py [outdir]     (matplotlib only; writes lvlN_*_large.png, ~5000 px wide)
After drawing, every figure is checked: no two labels may overlap, and no label may sit on a wire or symbol."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from matplotlib.transforms import Bbox

out = sys.argv[1] if len(sys.argv) > 1 else "figs_large"
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.default": "regular"})

VDD, VSS, BS, CELL, WC, GR, NOTE, REG, TIL, PK = ("#b33a2e", "#3b4a8c", "#52514e", "#2a78d6", "#1a8f66", "#8a6d1f",
                                                 "#77756f", "#d9541e", "#6b4bb8", "#c2185b")
FS = 32            # label size (pt): ~1 drawing unit per line
FT = 40            # title size
LW = 2.6
PX = 5000          # target width of every PNG in pixels (dpi chosen per figure, >= 150)
SC = 0.5           # inch per drawing unit


# ------------------------------------------------------------------ symbols (between two points p -> q) -------------
def _frame(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = np.linalg.norm(q - p)
    u = (q - p) / L
    return p, q, L, u, np.array([-u[1], u[0]])


def wire(ax, *pts, c="k", ls="-", lw=LW, z=2):
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z)


def dot(ax, p, c="k", open_=False, r=0.2):
    ax.add_patch(Circle(p, r, fc="white" if open_ else c, ec=c, lw=2.0, zorder=6))


def T(ax, x, y, s, c="k", ha="center", va="center", fs=FS, **kw):
    return ax.text(x, y, s, color=c, fontsize=fs, ha=ha, va=va, zorder=8, linespacing=1.15, **kw)


def res(ax, p, q, c="k", body=2.0, ls="-", amp=0.38):
    p, q, L, u, n = _frame(p, q)
    b = min(body, 0.8 * L)
    a0, a1 = p + u * (L - b) / 2, p + u * (L + b) / 2
    zz = [a0] + [a0 + u * b * (k + 0.5) / 6 + n * amp * (1 if k % 2 == 0 else -1) for k in range(6)] + [a1]
    wire(ax, p, a0, c=c, ls=ls); wire(ax, *zz, c=c, ls=ls); wire(ax, a1, q, c=c, ls=ls)


def cap(ax, p, q, c="k", ls="-", w=0.65, gap=0.2):
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * gap, c=c, ls=ls); wire(ax, m + u * gap, q, c=c, ls=ls)
    for s in (-1, 1):
        a = m + s * u * gap
        wire(ax, a - n * w, a + n * w, c=c, lw=LW + 1.2)


def ind(ax, p, q, c="k", body=2.0):
    p, q, L, u, n = _frame(p, q)
    b = min(body, 0.8 * L)
    a0 = p + u * (L - b) / 2
    t = np.linspace(0, np.pi, 20)
    pts = [a0]
    for k in range(4):
        c0 = a0 + u * b * (k + 0.5) / 4
        r = b / 8
        pts += [c0 - u * r * np.cos(tt) + n * r * 1.4 * np.sin(tt) for tt in t]
    wire(ax, p, a0, c=c); wire(ax, *pts, c=c); wire(ax, pts[-1], q, c=c)


def isrc(ax, p, q, c="k", r=0.8):
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * r, c=c); wire(ax, m + u * r, q, c=c)
    ax.add_patch(Circle(m, r, fc="white", ec=c, lw=LW, zorder=4))
    ax.annotate("", xy=m + u * r * 0.7, xytext=m - u * r * 0.7,
                arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color=c, lw=2.2), zorder=5)


def vsrc(ax, p, q, c="k", r=0.8):
    """+ terminal at p."""
    p, q, L, u, n = _frame(p, q)
    m = (p + q) / 2
    wire(ax, p, m - u * r, c=c); wire(ax, m + u * r, q, c=c)
    ax.add_patch(Circle(m, r, fc="white", ec=c, lw=LW, zorder=4))
    T(ax, *(m - u * r * 0.45), "+", c=c, fs=20)
    T(ax, *(m + u * r * 0.45), "−", c=c, fs=20)


def gnd(ax, p, c="k"):
    x, y = p
    for k, w in enumerate((0.7, 0.45, 0.2)):
        wire(ax, (x - w, y - 0.25 * k), (x + w, y - 0.25 * k), c=c)


def box(ax, x, y, w, h, ec, ls="-", fc="none", z=1, lw=2.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.4", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def title(fig, ax, x, y, main, sub=None, c="k"):
    """Bold title, then an optional subtitle on the same baseline right after it."""
    t = ax.text(x, y, main, fontsize=FT, weight="bold", ha="left", va="baseline", zorder=8)
    if sub:
        fig.canvas.draw()
        x1 = ax.transData.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1, 0]
        ax.text(x1 + 0.8, y, sub, fontsize=FS, color=c, ha="left", va="baseline", zorder=8)


def new(xlim, ylim):
    fig, ax = plt.subplots(figsize=((xlim[1] - xlim[0]) * SC, (ylim[1] - ylim[0]) * SC))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ overlap check --------------------------------
def check(fig, ax, name, pad=2.0):
    """Report label-label overlaps and labels that cover a drawn line or symbol (in display pixels)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip() and t.get_text() not in ("+", "−") and t.get_gid() != "nocheck"]
    bbs = [t.get_window_extent(r).expanded(1.0, 1.0) for t in texts]
    bad = []
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            if bbs[i].padded(pad).overlaps(bbs[j]):
                bad.append(f"text/text: {texts[i].get_text()!r} x {texts[j].get_text()!r}")
    # lines (sampled densely)
    segs = []
    for ln in ax.lines:
        xy = ax.transData.transform(np.column_stack(ln.get_data()))
        for a, b in zip(xy[:-1], xy[1:]):
            k = max(2, int(np.hypot(*(b - a)) / 3))
            segs.append(np.linspace(a, b, k))
    for p in ax.patches:
        if isinstance(p, Circle):
            c = ax.transData.transform(p.center)
            rr = ax.transData.transform((p.center[0] + p.radius, p.center[1]))[0] - c[0]
            th = np.linspace(0, 2 * np.pi, 60)
            segs.append(c + rr * np.column_stack([np.cos(th), np.sin(th)]))
        elif isinstance(p, FancyBboxPatch) and p.get_label() != "nocheck":
            v = p.get_path().vertices
            v = p.get_patch_transform().transform(v) if False else v
            pts = ax.transData.transform(p.get_path().vertices) if p.get_transform() == ax.transData else \
                p.get_transform().transform(p.get_path().vertices)
            for a, b in zip(pts[:-1], pts[1:]):
                k = max(2, int(np.hypot(*(b - a)) / 3))
                segs.append(np.linspace(a, b, k))
    P = np.vstack(segs) if segs else np.zeros((0, 2))
    for t, bb in zip(texts, bbs):
        b = bb.padded(-1.0)
        inside = (P[:, 0] > b.x0) & (P[:, 0] < b.x1) & (P[:, 1] > b.y0) & (P[:, 1] < b.y1)
        if inside.any():
            bad.append(f"text/line: {t.get_text()!r} ({inside.sum()} px)")
    # off-canvas
    W, H = fig.canvas.get_width_height()
    for t, bb in zip(texts, bbs):
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W or bb.y1 > H:
            bad.append(f"off canvas: {t.get_text()!r}")
    print(f"[{name}] {len(texts)} labels, {len(bad)} problems")
    for s in bad:
        print("   ", s)
    return bad


def save(fig, ax, fname):
    check(fig, ax, fname)
    dpi = max(150, PX / fig.get_size_inches()[0])
    fig.savefig(f"{out}/{fname}", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", f"{out}/{fname}")


# =====================================================================================================================
# Level 1: cell (nand2_x1, GT2N w31_svt, tt, 0.7 V)
# =====================================================================================================================
fig, ax = new((-14.5, 17.5), (-4.5, 14.5))
title(fig, ax, -14.3, 12.9, "Level 1 — cell", "(nand2_x1, GT2N, 0.7 V)", CELL)
YA, YB = 8.5, 0.0
XP, XR, XI = -9.0, -1.0, 9.0
wire(ax, (XP, YA), (XI, YA), c=VDD); wire(ax, (XP, YB), (XI, YB), c=VSS)
dot(ax, (XP, YA), VDD, True); dot(ax, (XP, YB), VSS, True)
T(ax, XP - 0.6, YA, "Vdd pin", c=VDD, ha="right", weight="bold")
T(ax, XP - 0.6, YA - 1.2, "→ VBPR", c=VDD, ha="right")
T(ax, XP - 0.6, YB, "Vss pin", c=VSS, ha="right", weight="bold")
T(ax, XP - 0.6, YB + 1.2, "→ VBPR", c=VSS, ha="right")
YQ = 4.6
res(ax, (XR, YA), (XR, YQ), CELL)
cap(ax, (XR, YQ), (XR, YB), CELL)
dot(ax, (XR, YQ), CELL)
T(ax, XR + 1.0, (YA + YQ) / 2, "R_esr\n5.74 kΩ", c=CELL, ha="left")
T(ax, XR + 1.1, (YQ + YB) / 2, "C_int\n0.688 fF", c=CELL, ha="left")
isrc(ax, (XI, YA), (XI, YB), CELL)
T(ax, XI + 1.2, YA / 2 + 0.75, "I(t)", c=CELL, ha="left", weight="bold")
T(ax, XI + 1.2, YA / 2 - 0.75, "+ I_leak", c=CELL, ha="left")
for p in ((XR, YA), (XI, YA), (XR, YB), (XI, YB)):
    dot(ax, p, CELL)
box(ax, -5.0, -1.2, 21.6, 11.0, CELL, ls="--")
T(ax, -4.5, 11.0, "cell model (one per placed cell)", c=CELL, ha="left", weight="bold")
T(ax, -14.3, -2.2, "C_int = C_dev 0.679 fF + C_gate–BPR 0.009 fF", c=NOTE, ha="left", va="top")
save(fig, ax, "lvl1_cell_large.png")

# =====================================================================================================================
# Level 2: region (one cell row between two slit-nTSV columns)
# =====================================================================================================================
fig, ax = new((-10, 38), (-11.5, 21.5))
title(fig, ax, -9.8, 20.0, "Level 2 — region", "(.subckt REG  aL aR bL bR)", REG)
YA, YB, YCT, YCB = 10.0, 0.0, 7.4, 2.6
XL, XR = 0.0, 28.0
CX = [8.0, 22.0]
for y, col in ((YA, VDD), (YB, VSS)):
    wire(ax, (XL, y), (12.6, y), c=col); wire(ax, (17.4, y), (XR, y), c=col)
    res(ax, (2.5, y), (5.5, y), col); res(ax, (9.2, y), (12.0, y), col)
    res(ax, (18.0, y), (20.8, y), col); res(ax, (23.0, y), (27.0, y), col)
    T(ax, 15.0, y, "· · ·", c=col, fs=40, weight="bold")
T(ax, 5.2, YA + 0.8, "R_BPR 24.3 Ω/µm", c=VDD, va="bottom")
T(ax, 5.2, YB - 0.8, "R_BPR", c=VSS, va="top")
cap(ax, (XL, YA), (XL, YB), WC)              # rail coupling, lumped at the nodes
T(ax, XL - 1.0, 5.0, "C_BPR–BPR\n0.050 fF/µm", c=WC, ha="right")
for x, nm in ((XL, "L"), (XR, "R")):
    dot(ax, (x, YA), VDD, True); dot(ax, (x, YB), VSS, True)
for i, x in enumerate(CX):
    res(ax, (x, YA), (x, YCT), "k", body=1.6)
    res(ax, (x, YCB), (x, YB), "k", body=1.6)
    dot(ax, (x, YA)); dot(ax, (x, YB))
    box(ax, x - 3.0, YCB, 6.0, YCT - YCB, CELL, fc="#2a78d614", z=3)
    T(ax, x, (YCT + YCB) / 2, ["cell 1", "cell M"][i] + "\n(level 1)", c=CELL)
T(ax, CX[1] - 0.8, (YA + YCT) / 2, "VBPR 32 Ω", c="k", ha="right")
box(ax, -0.6, -2.4, XR + 1.2, 15.6, REG, ls="--")
T(ax, 14.0, -3.0, "one cell row between two\nnTSV columns (12.6–50.4 µm)", c=REG, va="top")
for x, nm in ((XL, "L"), (XR, "R")):
    s = -1 if nm == "L" else 1
    T(ax, x + s * 0.8, YA - 0.9, f"a{nm}", c=VDD, ha="left" if s > 0 else "right", weight="bold")
    T(ax, x + s * 0.8, YB + 0.9, f"b{nm}", c=VSS, ha="left" if s > 0 else "right", weight="bold")
    for y0, y1, col in ((YA, YA + 7.0, VDD), (YB, YB - 7.0, VSS)):
        ym = y0 + (2.4 if y1 > y0 else -2.4)
        wire(ax, (x, y0), (x, ym), c=BS, ls="--")
        res(ax, (x, ym), (x, y1), BS, ls="--", body=2.2)
        wire(ax, (x - 1.6, y1), (x + 1.6, y1), c=col, lw=8)      # BM1 strap (section)
T(ax, XL - 1.0, YA + 4.7, "slit nTSV\n5.3 / 2.6 Ω", c=BS, ha="right")
T(ax, XL - 1.0, YB - 4.7, "slit nTSV", c=BS, ha="right")
T(ax, XR + 1.0, YA + 4.7, "shared with\nnext region", c=BS, ha="left")
T(ax, XL + 2.2, YA + 7.0, "Vdd BM1 strap (along y)", c=VDD, ha="left")
T(ax, XL + 2.2, YB - 7.0, "Vss BM1 strap (along y)", c=VSS, ha="left")
T(ax, 14.0, YA + 4.8, "dashed: added by the tile", c=BS, style="italic")
save(fig, ax, "lvl2_region_large.png")

# =====================================================================================================================
# Level 3: tile (regions + slit nTSVs + BM1 straps + global BM4/BRDL grid + bumps)
# =====================================================================================================================
fig, ax = new((-16, 65), (-32, 16.5))
title(fig, ax, -15.8, 15.0, "Level 3 — tile", "(regions + slit nTSVs + BM1 straps + global grid)", GR)
RY = {0: 0.0, 1: -7.0, 2: -14.0}
RCOL = {0: VDD, 1: VSS, 2: VDD}
TX = [0.0, 15.0, 30.0]
YG, YGS = 7.5, -22.0
OFF = 1.8                                  # stagger: Vdd strap at x - OFF, Vss strap at x + OFF
for p, y in RY.items():
    wire(ax, (TX[0], y), (TX[-1], y), c=RCOL[p], lw=6.0)
    T(ax, TX[-1] + 2.6, y, ["Vdd BPR", "Vss BPR", "Vdd BPR"][p], c=RCOL[p], ha="left", weight="bold")
for r, (ya, yb) in enumerate(((RY[0], RY[1]), (RY[1], RY[2]))):
    for j in range(2):
        x0, x1 = TX[j] + 3.5, TX[j + 1] - 3.5
        box(ax, x0, yb + 1.5, x1 - x0, ya - yb - 3.0, REG, fc="#d9541e18", z=3)
        T(ax, (x0 + x1) / 2, (ya + yb) / 2, f"REG {r},{j}", c=REG, weight="bold")
        for (xa, ya_), (xb, yb_) in (((TX[j] + 0.3, ya), (x0, ya - 1.5)), ((TX[j + 1] - 0.3, ya), (x1, ya - 1.5)),
                                     ((TX[j] + 0.3, yb), (x0, yb + 1.5)), ((TX[j + 1] - 0.3, yb), (x1, yb + 1.5))):
            wire(ax, (xa, ya_), (xb, yb_), c=REG, lw=1.4)
for j, x in enumerate(TX):
    xv, xs = x - OFF, x + OFF
    for p in (0, 2):                                   # Vdd slit nTSVs -> Vdd BM1 strap
        y = RY[p]
        res(ax, (x, y), (x, y + 2.4), "k", body=1.4, amp=0.32)
        wire(ax, (x, y + 2.4), (xv, y + 2.4), c=BS)
        dot(ax, (x, y), VDD)
    wire(ax, (xv, RY[2] + 2.4), (xv, -5.0), c=BS)
    res(ax, (xv, -5.0), (xv, -1.2), BS, body=2.0)
    wire(ax, (xv, -1.2), (xv, RY[0] + 2.4), c=BS)
    res(ax, (xv, RY[0] + 2.4), (xv, YG), GR, body=2.0)
    dot(ax, (xv, RY[0] + 2.4), BS); dot(ax, (xv, RY[2] + 2.4), BS); dot(ax, (xv, YG), GR)
    y = RY[1]                                          # Vss slit nTSV -> Vss BM1 strap
    res(ax, (x, y), (x, y - 2.4), "k", body=1.4, amp=0.32)
    dot(ax, (x, y), VSS)
    wire(ax, (x, y - 2.4), (xs, y - 2.4), c=BS)
    wire(ax, (xs, y - 2.4), (xs, -16.6), c=BS)
    res(ax, (xs, -16.6), (xs, YGS), GR, body=2.0)
    dot(ax, (xs, y - 2.4), BS); dot(ax, (xs, -16.6), BS); dot(ax, (xs, YGS), GR)
T(ax, TX[0] + 0.7, RY[0] + 1.2, "R_nTSV", c="k", ha="left", weight="bold")
T(ax, TX[0] - OFF - 0.8, -3.1, "R_BM1", c=BS, ha="right")
T(ax, TX[0] - OFF - 0.8, (RY[0] + 2.4 + YG) / 2, "R_via", c=GR, ha="right")
T(ax, TX[0] + OFF + 0.8, (-16.6 + YGS) / 2, "R_via", c=GR, ha="left")
for yg, col, nm in ((YG, VDD, "Vdd"), (YGS, VSS, "Vss")):
    off = -OFF if nm == "Vdd" else OFF
    pts = [TX[0] - 9.0] + [x + off for x in TX] + [TX[-1] + 10.0]
    for k in range(len(pts) - 1):
        res(ax, (pts[k], yg), (pts[k + 1], yg), GR, body=2.2)
    dot(ax, (pts[0], yg), col, True); dot(ax, (pts[-1], yg), col, True)
    T(ax, pts[0] - 0.6, yg, f"{nm}\ngrid port", c=col, ha="right", weight="bold")
    T(ax, pts[-1] + 0.6, yg, f"{nm}\ngrid port", c=col, ha="left", weight="bold")
    xb = TX[-1] + 5.0
    sg = 1 if nm == "Vdd" else -1
    dot(ax, (xb, yg), GR)
    res(ax, (xb, yg), (xb, yg + sg * 4.0), GR, body=2.0)
    res(ax, (xb, yg + sg * 4.0), (xb + 6.0, yg + sg * 4.0), GR, body=2.2)
    dot(ax, (xb + 6.0, yg + sg * 4.0), col, True)
    T(ax, xb + 6.6, yg + sg * 4.0, f"{nm} bump", c=col, ha="left", weight="bold")
    T(ax, xb - 0.8, yg + sg * 2.0, "BV4", c=GR, ha="right")
    T(ax, xb + 3.0, yg + sg * 4.8, "R_BRDL", c=GR, va="bottom" if sg > 0 else "top")
T(ax, 5.7, YG + 0.8, "R_BM4 (global grid)", c=GR, va="bottom")
T(ax, 9.3, YGS - 0.8, "R_BM4", c=GR, va="top")
yc = -10.5                                             # BM1-to-BM1 coupling (column 0)
cap(ax, (TX[0] - OFF, yc), (TX[0] + OFF, yc), PK, w=0.6)
dot(ax, (TX[0] - OFF, yc), PK); dot(ax, (TX[0] + OFF, yc), PK)
T(ax, TX[0] - OFF - 0.8, yc, "C_BM1", c=PK, ha="right")
XGC = TX[0] - 7.0                                      # grid coupling
dot(ax, (XGC, YG), GR); dot(ax, (XGC, YGS), GR)
cap(ax, (XGC, YG), (XGC, YGS), PK)
T(ax, XGC - 0.9, -3.5, "C_grid", c=PK, ha="right")
IX, IY = 55.5, 3.5                                     # slit nTSV pair network (inset)
box(ax, IX - 8.8, IY - 18.0, 17.6, 21.1, PK, ls="--")
T(ax, IX + 1.2, IY + 1.8, "slit nTSV pair (Si)", c=PK, weight="bold")


def marker(x, y, r=1.0):
    ax.add_patch(Circle((x, y), r, fc="white", ec=PK, lw=3.0, zorder=7))
    T(ax, x, y, "P", c=PK, weight="bold", gid="nocheck")


marker(IX - 6.2, IY + 1.8, 0.9)
# where the pair sits in the tile: between the Vdd slit (rail p) and the Vss slit (rail p+1) of one column
MX, MY = TX[2], (RY[0] + RY[1]) / 2
wire(ax, (MX, RY[0] - 0.25), (MX, RY[1] + 0.25), c=PK, ls=(0, (3, 2)), lw=3.0)
marker(MX, MY)
ax.annotate("", xy=(IX - 8.8, MY), xytext=(MX + 1.05, MY), zorder=6,
            arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.4", color=PK, lw=2.6, ls=(0, (4, 2))))
dot(ax, (IX, IY), VDD, True); T(ax, IX - 0.8, IY, "Vdd", c=VDD, ha="right", weight="bold")
cap(ax, (IX, IY), (IX, IY - 4.0), PK); T(ax, IX + 1.0, IY - 2.0, "C_MOS\n0.70 fF", c=PK, ha="left")
wire(ax, (IX - 2.4, IY - 4.0), (IX + 2.4, IY - 4.0), c=PK)
cap(ax, (IX - 2.4, IY - 4.0), (IX - 2.4, IY - 8.6), PK)
res(ax, (IX + 2.4, IY - 4.0), (IX + 2.4, IY - 8.6), PK, body=2.2)
T(ax, IX - 3.4, IY - 6.3, "C_Si", c=PK, ha="right")
T(ax, IX + 3.3, IY - 6.3, "R_Si", c=PK, ha="left")
wire(ax, (IX - 2.4, IY - 8.6), (IX + 2.4, IY - 8.6), c=PK)
cap(ax, (IX, IY - 8.6), (IX, IY - 12.6), PK); T(ax, IX + 1.0, IY - 10.6, "C_MOS\n0.10 fF", c=PK, ha="left")
dot(ax, (IX, IY - 12.6), VSS, True); T(ax, IX - 0.8, IY - 12.6, "Vss", c=VSS, ha="right", weight="bold")
T(ax, IX, IY - 14.6, "Vdd slit ↔ Vss slits\nof rails p ± 1", c=PK, va="top")
T(ax, -15.8, -28.0, "R_nTSV: Mo slit 40×420 nm 5.3 Ω, 40×840 nm 2.6 Ω\n"
  "R_BM1 1.87 Ω/µm   R_via 3.3 Ω   R_BM4 0.16 Ω/µm", c=NOTE, ha="left", va="top")
save(fig, ax, "lvl3_tile_large.png")

# =====================================================================================================================
# Level 4: chip (n x n reduced tiles + global grid + bumps + package)
# =====================================================================================================================
fig, ax = new((-7, 63), (-12.5, 22.5))
title(fig, ax, -6.8, 21.0, "Level 4 — chip", "(10 × 10 tiles + bumps + package)", TIL)
TXS = [0.0, 13.0, 26.0]
TW, TH = 10.0, 8.0
YPD, YPS = 16.5, -8.5
for k, x in enumerate(TXS):
    box(ax, x, 0, TW, TH, TIL, fc="#6b4bb812", z=3)
    T(ax, x + TW / 2, 6.6, f"tile {k + 1}", c=TIL, weight="bold")
    T(ax, x + TW / 2, 3.0, "reduced\nlevel 3", c="#333")
    nxt = TXS[k + 1] if k < len(TXS) - 1 else x + TW + 2.0
    for yy, col in ((5.8, VDD), (1.0, VSS)):
        wire(ax, (x + TW, yy), (nxt, yy), c=col)
        dot(ax, ((x + TW + nxt) / 2, yy) if k < len(TXS) - 1 else (nxt, yy), col)
    xb = x + 3.0
    res(ax, (xb, TH), (xb, TH + 4.0), VDD, body=2.0)
    ind(ax, (xb, TH + 4.0), (xb, YPD), VDD, body=2.0)
    dot(ax, (xb, YPD), VDD)
    xb2 = x + 7.0
    res(ax, (xb2, 0), (xb2, -4.0), VSS, body=2.0)
    ind(ax, (xb2, -4.0), (xb2, YPS), VSS, body=2.0)
    dot(ax, (xb2, YPS), VSS)
T(ax, TXS[0] + 3.0 - 0.8, TH + 2.0, "R_bump\n0.03 Ω", c=VDD, ha="right")
T(ax, TXS[0] + 3.0 - 0.8, TH + 6.2, "L_bump\n20 pH", c=VDD, ha="right")
T(ax, TXS[0] + 7.0 - 0.8, -2.0, "R_bump", c=VSS, ha="right")
T(ax, TXS[0] + 7.0 - 0.8, -6.2, "L_bump", c=VSS, ha="right")
T(ax, TXS[-1] + TW + 2.7, 5.8, "· · ·", c=VDD, ha="left", fs=40, weight="bold")
T(ax, TXS[-1] + TW + 2.7, 1.0, "· · ·", c=VSS, ha="left", fs=40, weight="bold")
T(ax, TXS[0] - 0.5, 5.8, "Vdd\ngrid", c=VDD, ha="right")
T(ax, TXS[0] - 0.5, 1.0, "Vss\ngrid", c=VSS, ha="right")
XP = 46.0
wire(ax, (TXS[0] + 3.0, YPD), (XP, YPD), c=VDD); wire(ax, (TXS[0] + 7.0, YPS), (XP, YPS), c=VSS)
T(ax, TXS[0] + 3.0, YPD + 0.8, "Vdd bumps of all tiles", c=VDD, ha="left", va="bottom")
T(ax, TXS[0] + 7.0, YPS - 0.8, "Vss bumps of all tiles", c=VSS, ha="left", va="top")
dot(ax, (XP, YPD), VDD); dot(ax, (XP, YPS), VSS)
T(ax, XP, YPD + 0.8, "pkg_vdd", c=VDD, va="bottom", weight="bold")
T(ax, XP, YPS - 0.8, "pkg_vss", c=VSS, va="top", weight="bold")
res(ax, (XP, YPD), (XP + 5.5, YPD), VDD, body=2.2)
ind(ax, (XP + 5.5, YPD), (XP + 11, YPD), VDD, body=2.2)
T(ax, XP + 2.75, YPD - 0.8, "R_pkg\n0.5 mΩ", c=VDD, va="top")
T(ax, XP + 8.25, YPD + 0.8, "L_pkg 20 pH", c=VDD, va="bottom")
vsrc(ax, (XP + 11, YPD), (XP + 11, YPD - 7.0), "k")
gnd(ax, (XP + 11, YPD - 7.0))
T(ax, XP + 12.1, YPD - 3.5, "VDD\n0.7 V", c="k", ha="left", weight="bold")
res(ax, (XP, YPS), (XP + 5.5, YPS), VSS, body=2.2)
ind(ax, (XP + 5.5, YPS), (XP + 11, YPS), VSS, body=2.2)
T(ax, XP + 2.75, YPS + 0.8, "R_pkg", c=VSS, va="bottom")
T(ax, XP + 8.25, YPS - 0.8, "L_pkg", c=VSS, va="top")
wire(ax, (XP + 11, YPS), (XP + 11, YPS - 1.5)); gnd(ax, (XP + 11, YPS - 1.5))
XC = XP - 3.0
res(ax, (XC, YPD), (XC, 7.0), NOTE, ls="--", body=2.2)
cap(ax, (XC, 7.0), (XC, YPS), NOTE, ls="--")
dot(ax, (XC, YPD), VDD); dot(ax, (XC, YPS), VSS)
T(ax, XC + 0.9, 11.75, "R_c_pkg", c=NOTE, ha="left")
T(ax, XC + 0.9, -0.75, "C_pkg\n(off)", c=NOTE, ha="left")
save(fig, ax, "lvl4_chip_large.png")
