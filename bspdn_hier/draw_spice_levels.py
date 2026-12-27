"""Diagrams that match the SPICE decks element for element (companions to draw_levels.py, which stays as it is):
   lvl1_cell_spice.png : out/spice/ex_cell.cir    (one cell, C_int as the single capacitor Cd)
   lvl4_chip_spice.png : out/spice/ex_chip_2x2.cir (2 x 2 full tile netlists + bumps + package)
Usage: python draw_spice_levels.py [outdir]"""
import os, sys
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "draw_levels.py"), encoding="utf-8").read()
exec(_src[:_src.index("# Level 1: cell")])          # the symbol helpers and colours of draw_levels.py
PKG = "#8a6d1f"

# ===================================================================== level 1: cell, as ex_cell.cir
fig, ax = new((-13, 23), (-6.5, 10.5), 0.5)
# ideal supply Vvdd
wire(ax, (-9, 8), (-4, 8), c=VDD); vsrc(ax, (-9, 8), (-9, 0), "k", text="Vvdd  vdd 0  DC 0.7", side=-1)
wire(ax, (-9, 0), (-4, 0), c="k"); gnd(ax, (-9, -0.2)); dot(ax, (-9, 8), VDD)
ax.text(-8.8, 8.3, "vdd", color=VDD, fontsize=9, ha="left", va="bottom")
ax.text(-8.8, -0.3, "0", color=VSS, fontsize=9, ha="left", va="top")
res(ax, (-4, 8), (0, 8), VDD, text="Rva  vdd ca  32 Ω  (VBPR)", side=1)
res(ax, (-4, 0), (0, 0), VSS, text="Rvb  0 cb  32 Ω  (VBPR)", side=-1)
for p, nm, va in (((0, 8), "ca", "bottom"), ((0, 0), "cb", "top")):
    dot(ax, p, CELL); ax.text(p[0] + 0.25, p[1] + (0.3 if va == "bottom" else -0.3), nm, color=CELL, fontsize=9, va=va)
wire(ax, (0, 8), (6, 8), c=CELL); wire(ax, (0, 0), (6, 0), c=CELL)
res(ax, (2, 8), (2, 4.2), CELL, text="Re  ca q  5739.93 Ω  (R_esr)", side=-1)
dot(ax, (2, 4.2), CELL); ax.text(2.3, 4.2, "q", color=CELL, fontsize=9, va="center")
cap(ax, (2, 4.2), (2, 0), CELL, text="Cd  q cb  6.881e-16 F\n(C_int = 0.688 fF: device\n+ gate-to-BPR, one capacitor)", side=-1)
isrc(ax, (6, 8), (6, 0), CELL, text="Gs  ca cb  wv_run 0  5.637e-08\n(VCCS: I = 5.637e-08 A/V · v(wv_run))", side=1)
for p in ((2, 8), (2, 0), (6, 8), (6, 0)):
    dot(ax, p, CELL)
# waveform source
vsrc(ax, (18, 6), (18, 2), NOTE, text="Vwv_run  wv_run 0  PWL(...)\nnormalised shape s(t),\nmean 1 per clock cycle", side=1)
wire(ax, (18, 2), (18, 1.2), c=NOTE); gnd(ax, (18, 1.0), NOTE)
dot(ax, (18, 6), NOTE); ax.text(18, 6.4, "wv_run", color=NOTE, fontsize=9, ha="center", va="bottom")
ax.annotate("", xy=(6.6, 4.6), xytext=(17.6, 6.0), arrowprops=dict(arrowstyle="->", color=NOTE, ls="--", lw=1.0))
ax.text(12.0, 5.6, "controls Gs", color=NOTE, fontsize=8, ha="center", va="bottom", rotation=-7)
notes = ("Element for element the deck out/spice/ex_cell.cir written by bspdn_tiles/write_spice_examples.py (nand2_x1, 0.7 V):\n"
         "  Vwv_run wv_run 0 PWL(...)   Rva vdd ca 32   Rvb 0 cb 32   Re ca q 5739.93082   Cd q cb 6.881018e-16   Gs ca cb wv_run 0 5.636943e-08   Vvdd vdd 0 DC 0.7\n"
         "• Cd is ONE capacitor. Its value already contains the device caps (0.679 fF) and the Liu et al. gate-to-BPR term (0.009 fF).\n"
         "• Gs is the cell's switching current: a voltage-controlled current source whose gain is the cell's mean current, driven by the\n"
         "   shared waveform node wv_run. In a static deck the same source is written as 'I... DC <I_avg>' instead.\n"
         "• In a tile deck the two VBPRs connect to the BPR rail nodes instead of the ideal supply (see the region .subckt).")
save(fig, ax, "Level 1 — cell, as the SPICE netlist (ex_cell.cir)", notes, "lvl1_cell_spice.png", (-12.5, -2.6))

# ===================================================================== level 4: chip, as ex_chip_2x2.cir
fig, ax = new((-4, 46), (-9, 27), 0.38)
TW, TH, GX, GY = 9.0, 6.0, 14.0, 12.0
for i in range(2):
    for j in range(2):
        x, y = j * GX, i * GY
        box(ax, x, y, TW, TH, TIL, f"T{i}_{j}_*\nfull tile netlist (stage 3)\nregions: BPR R, VBPR,\nRe–Cd–G per cell, C_BPR\nbackside: nTSV, BSM, grid,\nC_BSM, C_grid, nTSV pairs", fs=7.2, fc="#6b4bb80d")
        # bump branches: Rbmp - Lbmp - Vbmp(0 V) to pkg_vdd / pkg_vss (SPICE net names)
        for k, (xx, net, col) in enumerate(((x + 2.5, "pkg_vdd", VDD), (x + 5.0, "pkg_vss", VSS))):
            res(ax, (xx, y + TH), (xx, y + TH + 1.8), col, body=0.9)
            ind(ax, (xx, y + TH + 1.8), (xx, y + TH + 3.3), col, body=0.9)
            vsrc(ax, (xx, y + TH + 3.3), (xx, y + TH + 4.7), col, r=0.35)
            ax.text(xx, y + TH + 4.9, net, color=col, fontsize=7.5, ha="center", va="bottom", weight="bold")
            if i == 0 and j == 0 and k == 0:
                ax.text(xx - 0.5, y + TH + 0.9, "Rbmp 0.03", color=col, fontsize=6.8, ha="right", va="center")
                ax.text(xx - 0.5, y + TH + 2.55, "Lbmp 20p", color=col, fontsize=6.8, ha="right", va="center")
                ax.text(xx - 0.5, y + TH + 4.0, "Vbmp 0 V", color=col, fontsize=6.8, ha="right", va="center")
        ax.text(x + 3.75, y + TH + 4.2, "×2 each", color=NOTE, fontsize=6.8, ha="center", va="center")
# shared grid ports, merged into one node (alias)
for i in range(2):
    y = i * GY
    for yy, col in ((y + 4.2, VDD), (y + 1.8, VSS)):
        wire(ax, (TW, yy), (GX, yy), c=col); dot(ax, ((TW + GX) / 2, yy), col)
for j in range(2):
    x = j * GX
    for xx, col in ((x + 7.2, VDD), (x + 8.3, VSS)):
        wire(ax, (xx, TH), (xx, GY), c=col, ls="-"); dot(ax, (xx, (TH + GY) / 2 - 0.6), col)
ax.text((TW + GX) / 2, 2.9, "shared grid\nport = one node", color=NOTE, fontsize=7, ha="center", va="center")
# package
X0 = 31
for y0, net, col, v in ((20, "pkg_vdd", VDD, "DC 0.7"), (4, "pkg_vss", VSS, "DC 0")):
    dot(ax, (X0, y0), col); ax.text(X0, y0 + 0.4, net, color=col, fontsize=8.5, ha="center", va="bottom", weight="bold")
    res(ax, (X0, y0), (X0 + 4, y0), col, text=f"R{'pkgvdd' if v != 'DC 0' else 'pkgvss'}  0.5 mΩ", side=-1, fs=7.5)
    ind(ax, (X0 + 4, y0), (X0 + 8, y0), col, text="L  20 pH", side=-1, fs=7.5)
    wire(ax, (X0 + 8, y0), (X0 + 10, y0), c=col)
    vsrc(ax, (X0 + 10, y0), (X0 + 10, y0 - 4), "k", text=f"V {v}", side=1, fs=7.5)
    gnd(ax, (X0 + 10, y0 - 4.2))
ax.text(X0 - 0.5, 12, "All bump branches that end in\n'pkg_vdd' join at that one node\n(SPICE connects equal node names),\nsame for 'pkg_vss'.", color=NOTE, fontsize=7.5, ha="left", va="center")
notes = ("Element for element the deck out/spice/ex_chip_2x2.cir (validate.domain_netlist, validation scale): 11,200 cells, 65,302 R, 38,990 C, 16 bump branches.\n"
         "• Each box is a complete stage-3 tile netlist with every element name and node prefixed T<i>_<j>_ (templates [[0, 5], [3, 1]]). Nothing is reduced:\n"
         "   every cell keeps its own Re–Cd–G branch and every coupling cap is a separate C. (The 10 × 10 results use the reduced model of lvl4_chip.png instead.)\n"
         "• Grid ports at the same place on the shared edge of two tiles are merged into one node (Netlist.merge), so neighbouring tiles share them.\n"
         "• Bump: Rbmp 0.03 Ω – Lbmp 20 pH – Vbmp 0 V (ammeter) to pkg_vdd or pkg_vss. Package per net: R 0.5 mΩ – L 20 pH – ideal source (0.7 V / 0 V).\n"
         "• C_pkg is 0 (off) in config.toml, so the deck has no package decap.")
save(fig, ax, "Level 4 — chip, as the SPICE netlist (2 × 2 tiles, ex_chip_2x2.cir)", notes, "lvl4_chip_spice.png", (-3.5, -2.2))
