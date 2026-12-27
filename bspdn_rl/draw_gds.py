"""draw_gds.py -- pictures of the RL design read back from its GDS (out/rl_design_<package>.gds).

    python draw_gds.py lidded

figs/gds/gds_die_<pkg>     whole die: every tile's design (BSM straps = nTSV columns), hottest tile boxed
figs/gds/gds_tile_<pkg>    the hottest tile: nTSV slits (dots), BSM straps, global grid, bumps
figs/gds/gds_zoom_<pkg>    a few um around one nTSV column: cells, BPR rails, Mo slits, keep-out;
                           hottest tile (slit-first) next to a standard tile (50 nm keep-out)
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import gdstk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Rectangle, Patch
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "figs", "gds")
os.makedirs(OUTD, exist_ok=True)
NAVY, INK, INK2, ORANGE = "#0f3d7e", "#191919", "#666666", "#f47230"
VDD, VSS = "#dc3c3d", "#257de0"
PITCH_COL = {25.2: "#cce3fd", 12.6: "#6aabf1", 6.3: "#1757ac"}
L = dict(TILE=(0, 0), OUTLINE=(100, 0), GATE=(7, 0), M1=(15, 0), BPR_VDD=(40, 1), BPR_VSS=(40, 2), NTSV_VDD=(41, 1),
         NTSV_VSS=(41, 2), LINER=(41, 10), BOT_VDD=(41, 11), BOT_VSS=(41, 12), KOZ=(42, 0), BSM_VDD=(43, 1), BSM_VSS=(43, 2),
         GX_VDD=(46, 1), GX_VSS=(46, 2), GY_VDD=(47, 1), GY_VSS=(47, 2), BUMP_VDD=(48, 1), BUMP_VSS=(48, 2))
plt.rcParams.update({"font.size": 22})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUTD, f"{name}.{ext}"), dpi=160 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def opt_of(cell_name):
    nm = cell_name.replace("TILE_", "")
    p = float(nm[1:6])
    sfx = nm.rsplit("_", 1)[1]
    return nm, p, "S" in sfx, "W" in sfx


def short(cell_name):
    nm, p, sf, w = opt_of(cell_name)
    return {25.2: "S", 12.6: "M", 6.3: "D"}[p] + ("s" if sf else "") + ("w" if w else "")


def layer_polys(cell, key, origin=(0, 0)):
    ly, dt = L[key]
    return [p.points + np.asarray(origin) for p in cell.polygons if p.layer == ly and p.datatype == dt]


def add(ax, polys, **kw):
    if polys:
        ax.add_collection(PolyCollection(polys, **kw))


def polys_in(cell, win):
    """Flattened polygons of cell inside window (x0, y0, x1, y1), as {(layer, datatype): [points]}."""
    x0, y0, x1, y1 = win
    out = {}

    def hit(bb):
        return bb is not None and not (bb[1][0] < x0 or bb[0][0] > x1 or bb[1][1] < y0 or bb[0][1] > y1)

    for p in cell.polygons:
        if hit(p.bounding_box()):
            out.setdefault((p.layer, p.datatype), []).append(p.points)
    for r in cell.references:
        if not hit(r.bounding_box()):
            continue
        rep = r.repetition
        if rep is not None and rep.size > 50:                   # long run of cells: keep only the elements near the window
            cw = r.cell.bounding_box()
            sx = rep.spacing[0] if rep.spacing is not None else 0
            k0 = max(0, int((x0 - r.origin[0] - cw[1][0]) // sx)) if sx else 0
            k1 = min(rep.columns, int((x1 - r.origin[0]) // sx) + 2) if sx else rep.columns
            for k in range(k0, k1):
                q = gdstk.Reference(r.cell, (r.origin[0] + k * sx, r.origin[1]), x_reflection=r.x_reflection)
                for p in q.get_polygons():
                    out.setdefault((p.layer, p.datatype), []).append(p.points)
        else:
            for p in r.get_polygons():
                if hit(p.bounding_box()):
                    out.setdefault((p.layer, p.datatype), []).append(p.points)
    return out


def main(package="lidded"):
    lib = gdstk.read_gds(os.path.join(HERE, "out", f"rl_design_{package}.gds"))
    top = next(c for c in lib.cells if c.name == "BSPDN_RL_DIE")
    v = json.load(open(os.path.join(HERE, "out", f"verify_{package}.json")))
    T = 100.8
    # hottest tile from the power map used by verify (project map)
    sys.path.insert(0, HERE)
    import tomllib
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bspdn_tiles"))
    from bspdn_tiles import config as bc, powermap as pm
    cfg = bc.load_config(os.path.join(os.path.dirname(HERE), "bspdn_tiles", "config.toml"))
    der = type("D", (), dict(n_tiles=10, tile_um=T))
    P = pm.synthetic_map(cfg, der)
    hi, hj = np.unravel_index(P.argmax(), P.shape)
    tiles = {}
    for r in top.references:
        j, i = int(round(r.origin[0] / T)), int(round(r.origin[1] / T))
        tiles[(i, j)] = (r.cell, r.origin)

    # ---- 1. whole die ------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 14.5))
    for (i, j), (c, o) in tiles.items():
        nm, p, sf, w = opt_of(c.name)
        ax.add_patch(Rectangle(o, T, T, fc=PITCH_COL[p], ec="white", lw=2))
        add(ax, [q for q in layer_polys(c, "GX_VDD", o) + layer_polys(c, "GX_VSS", o)], fc="#bbbbbb", ec="none", alpha=0.5)
        add(ax, layer_polys(c, "BSM_VDD", o) + layer_polys(c, "BSM_VSS", o), fc=NAVY, ec=NAVY, lw=1.0)
        s = short(c.name)
        if s != "S":
            ax.text(o[0] + T / 2, o[1] + T / 2, s, ha="center", va="center", fontsize=30, fontweight="bold", color=INK,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.add_patch(Rectangle((hj * T, hi * T), T, T, fc="none", ec=ORANGE, lw=6))
    ax.set_xlim(0, 10 * T); ax.set_ylim(0, 10 * T); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    ax.set_title(f"RL design GDS, {package} (1.01 mm die)", fontsize=30, fontweight="bold", color=NAVY)
    ax.legend(handles=[Patch(color=PITCH_COL[25.2], label="S 25.2 µm"), Patch(color=PITCH_COL[12.6], label="M 12.6 µm"),
                       Patch(color=NAVY, label="BSM strap pair"), Patch(fc="none", ec=ORANGE, lw=4, label="hottest tile")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=22)
    fig.text(0.5, -0.04, "s = slit-first (no keep-out) · w = wide BSM · vertical lines = BSM straps on the nTSV columns",
             ha="center", fontsize=17, color=INK2)
    save(fig, f"gds_die_{package}")

    # ---- 2. hottest tile ---------------------------------------------------------------------------------------
    c, o = tiles[(hi, hj)]
    nm, p, sf, w = opt_of(c.name)
    fig, ax = plt.subplots(figsize=(14, 14.5))
    for k, col, a in (("GX_VDD", VDD, .18), ("GX_VSS", VSS, .18), ("GY_VDD", VDD, .25), ("GY_VSS", VSS, .25)):
        add(ax, layer_polys(c, k), fc=col, ec="none", alpha=a)
    add(ax, layer_polys(c, "BSM_VDD"), fc=VDD, ec="none")
    add(ax, layer_polys(c, "BSM_VSS"), fc=VSS, ec="none")
    xs = {"VDD": [], "VSS": []}
    for r in c.references:
        if r.cell.name.startswith("NTSV_"):
            xs["VDD" if "_VDD_" in r.cell.name else "VSS"].append(r.origin)
    for k, col in (("BUMP_VDD", VDD), ("BUMP_VSS", VSS)):
        for q in layer_polys(c, k):
            ax.add_patch(MPoly(q, fc="none", ec=col, lw=3))
    ax.set_xlim(0, T); ax.set_ylim(0, T); ax.set_aspect("equal")
    ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
    n_ntsv = len(xs["VDD"]) + len(xs["VSS"])
    ax.set_title(f"Hottest tile: {short(c.name)}, {p} µm pitch\n{n_ntsv:,} Mo slits" + (", slit-first" if sf else ""),
                 fontsize=28, fontweight="bold", color=NAVY)
    ax.legend(handles=[Patch(color=VDD, label="Vdd"), Patch(color=VSS, label="Vss"),
                       plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=16, label="bump")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, fontsize=20)
    fig.text(0.5, -0.02, f"thin lines = nTSV columns: BSM strap pair over {len(xs['VDD']) // max(1, len(set(round(q[0], 2) for q in xs['VDD']))):,} slits per net · wide bands = global grid", ha="center", fontsize=17, color=INK2)
    save(fig, f"gds_tile_{package}")

    # ---- 3. close zoom: hottest tile vs a standard tile --------------------------------------------------------------
    std = next(((ij, v_) for ij, v_ in tiles.items() if not opt_of(v_[0].name)[2]), None)
    panels = [("hottest tile: slit-first", c)] + ([("standard tile: 50 nm keep-out", std[1][0])] if std else [])
    fig, axs = plt.subplots(1, len(panels), figsize=(10.5 * len(panels), 9.5), squeeze=False)
    for ax, (title, cc) in zip(axs[0], panels):
        xc = None
        for r in cc.references:
            if r.cell.name.startswith("NTSV_VDD"):
                xc = r.origin if xc is None or (abs(r.origin[1] - 50) < abs(xc[1] - 50)) else xc
        win = (xc[0] - 1.0, xc[1] - 0.62, xc[0] + 1.4, xc[1] + 0.82)
        G = polys_in(cc, win)
        get = lambda k: G.get(L[k], [])
        add(ax, get("OUTLINE"), fc="#f3f3f3", ec="#9a9a9a", lw=1.2)
        add(ax, get("GATE"), fc="#7a7a7a", ec="none", alpha=0.8)
        add(ax, get("M1"), fc="#c9b8f0", ec="#6a4ce2", lw=1)
        add(ax, get("BPR_VDD"), fc=VDD, ec="none", alpha=0.45)
        add(ax, get("BPR_VSS"), fc=VSS, ec="none", alpha=0.45)
        add(ax, get("BSM_VDD"), fc=VDD, ec="none", alpha=0.12)
        add(ax, get("BSM_VSS"), fc=VSS, ec="none", alpha=0.12)
        add(ax, get("LINER"), fc="#fff3c4", ec="#d28e05", lw=1.5)
        add(ax, get("NTSV_VDD"), fc="#8b0000", ec="none")
        add(ax, get("NTSV_VSS"), fc="#0e3d7e", ec="none")
        add(ax, get("KOZ"), fc=ORANGE, ec=ORANGE, lw=2)
        ax.set_xlim(win[0], win[2]); ax.set_ylim(win[1], win[3]); ax.set_aspect("equal")
        ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
        ax.set_title(f"{title}\n{opt_of(cc.name)[0]}", fontsize=24, fontweight="bold", color=NAVY)
    fig.legend(handles=[Patch(color="#8b0000", label="Mo slit Vdd"), Patch(color="#0e3d7e", label="Mo slit Vss"),
                        Patch(fc="#fff3c4", ec="#d28e05", label="liner"), Patch(fc="none", ec=ORANGE, lw=3, label="keep-out"),
                        Patch(color=VDD, alpha=0.45, label="BPR Vdd"), Patch(color=VSS, alpha=0.45, label="BPR Vss"),
                        Patch(fc="#f3f3f3", ec="#9a9a9a", label="cell"), Patch(color="#7a7a7a", label="gate")],
               loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=4, frameon=False, fontsize=20)
    fig.suptitle("Close zoom on one nTSV column (40 × 420 nm slits along the rail)", fontsize=28, fontweight="bold",
                 color=NAVY, y=1.02)
    save(fig, f"gds_zoom_{package}")
    print("hottest tile", (hi, hj), c.name, "standard", std[1][0].name if std else None)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lidded")
