"""Circuit diagrams of the hierarchical BSPDN model (region netlist + tile composition)."""
import schemdraw, schemdraw.elements as e
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "figs"
VDD_C, VSS_C, BSM_C, CELL_C, WIRE_C = "#b33a2e", "#3b4a8c", "#52514e", "#2a78d6", "#1baf7a"

# ------------------------------------------------------------------------------------------------------------
# Figure A: one cell region with its taps, nTSVs and BSM (full netlist)
# ------------------------------------------------------------------------------------------------------------
schemdraw.config(fontsize=9, lw=1.3)
d = schemdraw.Drawing(show=False)
Y_BD, Y_A, Y_CT, Y_CB, Y_B, Y_BS = 17.0, 12.0, 10.0, 3.0, 1.0, -4.0
XL, XR, XP = 0.0, 30.0, -5.0
cells = [(6.0, "cell 1"), (14.0, "cell i"), (24.0, "cell M")]

# pads and BSM lines
d += e.Dot(open=True).at((XP, Y_BD)).label("pad Vdd  0.7 V", "left", color=VDD_C)
d += e.Resistor().at((XP, Y_BD)).to((XL, Y_BD)).label("R_BSM feed", "top").color(BSM_C)
d += e.Dot().at((XL, Y_BD))
d += e.Resistor().at((XL, Y_BD)).to((XR, Y_BD)).label("R_BSM = 2 Ω/µm × region length (BSM under the Vdd rail)", "top").color(BSM_C)
d += e.Dot().at((XR, Y_BD))
d += e.Line().at((XR, Y_BD)).to((XR + 2.5, Y_BD)).color(BSM_C)
d += e.Label().at((XR + 2.7, Y_BD)).label("next tap →", "right", color=BSM_C)
d += e.Dot(open=True).at((XP, Y_BS)).label("pad Vss  0 V", "left", color=VSS_C)
d += e.Resistor().at((XP, Y_BS)).to((XL, Y_BS)).label("R_BSM feed", "bottom").color(BSM_C)
d += e.Dot().at((XL, Y_BS))
d += e.Resistor().at((XL, Y_BS)).to((XR, Y_BS)).label("R_BSM (BSM under the Vss rail)", "bottom").color(BSM_C)
d += e.Dot().at((XR, Y_BS))
d += e.Line().at((XR, Y_BS)).to((XR + 2.5, Y_BS)).color(BSM_C)
d += e.Label().at((XR + 2.7, Y_BS)).label("next tap →", "right", color=BSM_C)

# nTSVs at both taps
for x, nm in ((XL, "L"), (XR, "R")):
    d += e.Resistor().at((x, Y_BD)).to((x, Y_A)).color("#222")
    d += e.Resistor().at((x, Y_B)).to((x, Y_BS)).color("#222")
    d += e.Dot().at((x, Y_A)).label(f"a{nm}", "left" if nm == "L" else "right", color=VDD_C)
    d += e.Dot().at((x, Y_B)).label(f"b{nm}", "left" if nm == "L" else "right", color=VSS_C)
# BSM / nTSV pair coupling at the right tap
d += e.Line().at((XR, Y_BD)).to((XR + 1.6, Y_BD)).color(WIRE_C)
d += e.Line().at((XR + 1.6, Y_BD)).to((XR + 1.6, (Y_BD + Y_BS) / 2 + 0.6)).color(WIRE_C)
d += e.Capacitor().at((XR + 1.6, (Y_BD + Y_BS) / 2 + 0.6)).to((XR + 1.6, (Y_BD + Y_BS) / 2 - 0.6)).label("C_BSM + C_nTSV\npair coupling", "right").color(WIRE_C)
d += e.Line().at((XR + 1.6, (Y_BD + Y_BS) / 2 - 0.6)).to((XR + 1.6, Y_BS)).color(WIRE_C)
d += e.Line().at((XR + 1.6, Y_BS)).to((XR, Y_BS)).color(WIRE_C)

# BPR rails, segmented at every cell
xs = [XL] + [c[0] for c in cells] + [XR]
for k in range(len(xs) - 1):
    a, b = xs[k], xs[k + 1]
    if k == 2:                                  # gap with dots between cell i and cell M
        for y, col in ((Y_A, VDD_C), (Y_B, VSS_C)):
            d += e.Resistor().at((a, y)).to((a + 2.6, y)).color(col)
            d += e.Label().at((a + 4.0, y)).label("· · ·", color=col)
            d += e.Resistor().at((a + 5.4, y)).to((b, y)).color(col)
        continue
    lab = "R_BPR = 24.3 Ω/µm × Δx" if k == 1 else ""
    d += e.Resistor().at((a, Y_A)).to((b, Y_A)).label(lab, "top").color(VDD_C)
    d += e.Resistor().at((a, Y_B)).to((b, Y_B)).label("R_BPR (Vss rail)" if k == 1 else "", "bottom").color(VSS_C)
d += e.Label().at((19.2, Y_A + 1.0)).label("Vdd BPR", color=VDD_C)
d += e.Label().at((19.2, Y_B - 1.0)).label("Vss BPR", color=VSS_C)

# cells
for i, (x, nm) in enumerate(cells):
    d += e.Dot().at((x, Y_A)); d += e.Dot().at((x, Y_B))
    d += e.Resistor().at((x, Y_A)).to((x, Y_CT)).color("#222")
    d += e.Resistor().at((x, Y_CB)).to((x, Y_B)).color("#222")
    xl, xr = x - 1.6, x + 1.6
    d += e.Line().at((xl, Y_CT)).to((xr, Y_CT)).color(CELL_C)
    d += e.Line().at((xl, Y_CB)).to((xr, Y_CB)).color(CELL_C)
    ym = (Y_CT + Y_CB) / 2
    d += e.Resistor().at((xl, Y_CT)).to((xl, ym)).color(CELL_C)
    d += e.Capacitor().at((xl, ym)).to((xl, Y_CB)).color(CELL_C)
    d += e.SourceI().at((xr, Y_CT)).down().length(Y_CT - Y_CB).color(CELL_C)
    d += e.Label().at((x, Y_CB - 0.35)).label(nm, "bottom", fontsize=8.5, color=CELL_C)
    # rail-pair wire capacitance lumped at this node
    xw = x + 3.4
    d += e.Line().at((x, Y_A)).to((x, Y_A)).color(WIRE_C)
    d += e.Capacitor().at((xw, Y_A)).to((xw, Y_B)).color(WIRE_C)
    d += e.Dot().at((xw, Y_A)); d += e.Dot().at((xw, Y_B))

# boxes: cell model, region subckt
d.draw(show=False)
fig = d.fig
ax = fig.ax
b = cells[0][0]
ax.add_patch(FancyBboxPatch((b - 3.1, Y_CB - 1.2), 5.5, Y_CT - Y_CB + 1.9, boxstyle="round,pad=0.05,rounding_size=0.3",
                            fc="none", ec=CELL_C, lw=1, ls="--"))
ax.text(b - 2.55, (Y_CT + Y_CB) / 2, "Level 1: cell model", color=CELL_C, fontsize=9, va="center", ha="center", rotation=90, weight="bold")
T = dict(fontsize=7.8)
for x, nm in ((XL, "L"), (XR, "R")):
    for y0, y1 in ((Y_BD, Y_A), (Y_B, Y_BS)):
        ax.text(x + (-0.6 if nm == "L" else 0.6), (y0 + y1) / 2, "R_nTSV\n6 Ω", ha="right" if nm == "L" else "left", va="center", **T)
for i, (x, nm) in enumerate(cells):
    ax.text(x - 0.5, (Y_A + Y_CT) / 2, "VBPR 32 Ω", ha="right", va="center", **T)
    ax.text(x - 0.5, (Y_CB + Y_B) / 2, "VBPR 32 Ω", ha="right", va="center", **T)
    if i == 0:
        ym = (Y_CT + Y_CB) / 2
        ax.text(x - 1.6 + 0.55, (Y_CT + ym) / 2, "R_esr", ha="left", va="center", color=CELL_C, **T)
        ax.text(x - 1.6 + 0.55, (ym + Y_CB) / 2 - 0.3, "C_int", ha="left", va="center", color=CELL_C, **T)
        ax.text(x + 1.6 - 0.65, ym, "I(t)\n+ I_leak", ha="right", va="center", color=CELL_C, **T)
        ax.text(x + 3.4 + 0.4, (Y_A + Y_B) / 2 - 1.5, "C_wire\n(BPR pair\n+ device)", ha="left", va="center", color=WIRE_C, **T)
ax.add_patch(FancyBboxPatch((XL + 0.25, Y_B - 2.0), XR - XL - 0.5, Y_A - Y_B + 4.0, boxstyle="round,pad=0.05,rounding_size=0.4",
                            fc="none", ec="#eb6834", lw=1.4, ls="--"))
ax.text(XL + 0.6, Y_B - 2.4, "Level 2: cell region .subckt   ports aL aR bL bR (+ band nodes)", color="#eb6834", fontsize=9.5, va="top", weight="bold")
ax.text(XR + 0.2, Y_BS - 2.6, "Level 3 (tile): pads, BSM lines, nTSVs, BSM / nTSV coupling", color=BSM_C, fontsize=9.5, ha="right", weight="bold")
fig.fig.savefig(f"{out}/fig10_region_schematic.png", dpi=170, bbox_inches="tight", facecolor="white")

# ------------------------------------------------------------------------------------------------------------
# Figure B: how regions compose into a tile (shared rails, half-rails tied at taps and band nodes)
# ------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 6.8))
ax.set_xlim(-3.3, 15.2); ax.set_ylim(-1.6, 8.4); ax.axis("off")
nrow, ncol, W, H = 3, 3, 4.0, 2.0
rails = [("Vdd", VDD_C), ("Vss", VSS_C), ("Vdd", VDD_C), ("Vss", VSS_C)]
for p, (nm, col) in enumerate(rails):
    y = p * H + 0.5
    shared = 0 < p < nrow
    if shared:
        ax.plot([0, ncol * W], [y + 0.12, y + 0.12], color=col, lw=2.2)
        ax.plot([0, ncol * W], [y - 0.12, y - 0.12], color=col, lw=2.2)
    else:
        ax.plot([0, ncol * W], [y, y], color=col, lw=3.2)
    ax.text(-0.2, y, f"rail {p}: {nm}" + ("\nshared: two half-rails\n(2 x R each)" if shared else "\nedge rail (1 x R)"), ha="right", va="center",
            fontsize=8.5, color=col)
    # BSM line + pad below each rail, drawn as a thin grey line offset
    for j in range(ncol + 1):
        x = j * W
        ax.plot([x], [y], marker="s", ms=8, color="#222", zorder=5)
        if shared:
            ax.plot([x, x], [y - 0.12, y + 0.12], color="#222", lw=2.4, zorder=4)
        for k in range(4):                      # band nodes, K = 4
            if j < ncol and shared:
                xb = x + (k + 0.5) * W / 4
                ax.plot([xb, xb], [y - 0.12, y + 0.12], color=col, lw=1.6)
                ax.plot([xb], [y + 0.12], "o", ms=3.2, color=col); ax.plot([xb], [y - 0.12], "o", ms=3.2, color=col)
for r in range(nrow):
    for c in range(ncol):
        x0, y0 = c * W, r * H + 0.5
        ax.add_patch(FancyBboxPatch((x0 + 0.25, y0 + 0.4), W - 0.5, H - 0.8, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#eb683414", ec="#eb6834", lw=1.1))
        ax.text(x0 + W / 2, y0 + H / 2, f"REG {r},{c}\n(.subckt, K bands)", ha="center", va="center", fontsize=8.5)
# legend-like notes
ax.plot([], [], "s", color="#222", ms=8, label="tap: nTSV landing (6 Ω up to the BSM line of that rail)")
ax.plot([], [], "o", color="#52514e", ms=4, label="band node: both rows' half-rails tied here")
ax.plot([], [], color="#222", lw=2.4, label="tie at the tap")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=8.5)
for p in range(nrow + 1):
    y = p * H + 0.5
    ax.annotate("", xy=(ncol * W + 0.1, y), xytext=(ncol * W + 1.5, y), arrowprops=dict(arrowstyle="-", color="#9a9890", ls=":"))
ax.text(ncol * W + 0.4, nrow * H + 1.35, "BSM line under every rail runs along the row,\nfed from the pad at the left; an nTSV drops to the rail at each tap",
        fontsize=8.5, color=BSM_C, va="bottom")
ax.text(-3.2, nrow * H + 1.35, "Level 3: tile = rows × regions", fontsize=10.5, weight="bold", va="bottom")
fig.savefig(f"{out}/fig11_tile_schematic.png", dpi=170, bbox_inches="tight", facecolor="white")
