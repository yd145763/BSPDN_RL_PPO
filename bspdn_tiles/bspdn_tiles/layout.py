"""
layout.py -- abstract layout of a tile (and of the whole domain) as GDS (gdstk) and PNG (matplotlib).

The standard cell is abstracted to its outline, one gate stripe per CPP and its LEF M1 pin rectangles.  With
pdk.use_pdk_gds = true in config.toml the real GT2N cell layout is read from the PDK GDS
(GAA_PDK/GT2N/gds/gt2_6t_std_cells_<flavor>.gds) and referenced instead, and the tile's own layers move to the PDK layer
numbers (see LAYERS_PDK below) so nothing clashes with the cell's layers.  Cells are placed
as GDS array references (one reference per run of consecutive placed cells in a row), so the full 100 um tile with
~5e5 cells stays a few MB.  Odd rows are mirrored about x (flipped rows, Vdd rail shared with the row below).

nTSVs are slits (Zhao et al., TED 2024): NTSV_* is the Mo slit w x l at the BPR end (the drawn front-side CD), NTSV_LINER
its footprint with the SiO2 liner, NTSV_BOT_* the narrow backside end after the etch taper (what lands on BM1), and KOZ the
keep-out rectangle (outline).

GDS layers (layer, datatype) -- an abstract map, not the GT2N tech layer map:
"""
from __future__ import annotations
import numpy as np

LAYERS = {
    "TILE": (0, 0), "OUTLINE": (100, 0), "GATE": (7, 0), "M1": (15, 0), "BPR_VDD": (40, 1), "BPR_VSS": (40, 2),
    "NTSV_VDD": (41, 1), "NTSV_VSS": (41, 2), "NTSV_LINER": (41, 10), "NTSV_BOT_VDD": (41, 11), "NTSV_BOT_VSS": (41, 12),
    "KOZ": (42, 0), "BSM_VDD": (43, 1), "BSM_VSS": (43, 2),
    "GRIDX_VDD": (46, 1), "GRIDX_VSS": (46, 2), "GRIDY_VDD": (47, 1), "GRIDY_VSS": (47, 2), "BUMP_VDD": (48, 1),
    "BUMP_VSS": (48, 2), "TEXT": (63, 0),
}
__doc__ += "\n".join(f"    {k:10s} {v}" for k, v in LAYERS.items())

# With pdk.use_pdk_gds = true.  The abstract map above clashes with the GT2N layer map (gt2_techfile.layermap):
# GATE 7/0 = PSEL, KOZ 42/0 = V4 drawing, BPR 40/x sits on M4 (40), GRIDY 47/x on V5 (47).  So the tile layers that exist in
# the PDK go to the PDK layer number (BPR, BV0 for the nTSV, BM1 / BM4 / BRDL or whatever bsm.layer, global_grid.x_layer and
# y_layer name, looked up in the layermap), with datatype 1 = Vdd, 2 = Vss (datatypes the PDK does not use: it has 0 drawing,
# 20 label, 251 pin, 250 boundary), and the purely abstract ones go to layer numbers the PDK does not use.
# OUTLINE / GATE / M1 are not drawn: the PDK cell has its own prBoundary 235/250, GATE 3/0, M1 25/0 ...
_PDK_DEFAULT_NUM = {"BPR": 8, "BV0": 910, "BM1": 920, "BM2": 940, "BM3": 960, "BM4": 980, "BRDL": 1000}
LAYERS_PDK_EXTRA = {"TILE": (0, 0), "KOZ": (1101, 0), "BUMP_VDD": (1110, 1), "BUMP_VSS": (1110, 2), "TEXT": (63, 0)}


def _read_layermap(path):
    num = {}
    if path and __import__("os").path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            f = line.split()
            if len(f) >= 4 and not f[0].startswith("#") and f[1] == "drawing":
                num[f[0]] = int(f[2])
    return num


def layer_map(cfg=None, layermap_path=None):
    """The (layer, datatype) map the GDS uses: LAYERS (abstract), or the PDK-aligned map when pdk.use_pdk_gds is true."""
    if not use_pdk_gds(cfg):
        return dict(LAYERS)
    num = dict(_PDK_DEFAULT_NUM)
    num.update(_read_layermap(layermap_path))
    L = dict(LAYERS_PDK_EXTRA)
    for key, name in (("BPR", "BPR"), ("NTSV", "BV0"), ("BSM", cfg.bsm.layer), ("GRIDX", cfg.global_grid.x_layer),
                      ("GRIDY", cfg.global_grid.y_layer)):
        n = num[name]
        L[f"{key}_VDD"], L[f"{key}_VSS"] = (n, 1), (n, 2)
    n = num["BV0"]
    L.update({"NTSV_LINER": (n, 10), "NTSV_BOT_VDD": (n, 11), "NTSV_BOT_VSS": (n, 12)})
    return L


def use_pdk_gds(cfg):
    return bool(cfg is not None and getattr(cfg.pdk, "use_pdk_gds", False))


def pdk_gds_files(cfg):
    """(cell GDS, layermap) of the GT2N PDK, extracted from pdk.zip_path into pdk.extract_to when not there yet."""
    import os, zipfile
    P = cfg.pdk
    members = [f"GAA_PDK/GT2N/gds/gt2_6t_std_cells_{P.flavor}.gds", "GAA_PDK/GT2N/techlib/gt2_techfile.layermap"]
    extract = os.path.join(cfg._dir, P.extract_to)
    zip_path = os.path.join(cfg._dir, P.zip_path)
    for cand in (extract, cfg._dir):
        paths = [os.path.join(cand, m) for m in members]
        if os.path.exists(paths[0]):
            return paths[0], paths[1]
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"pdk.use_pdk_gds = true but neither {os.path.join(extract, members[0])} nor the PDK zip "
                                f"{zip_path} exists")
    with zipfile.ZipFile(zip_path) as z:
        for m in members:
            z.extract(m, extract)
    return tuple(os.path.join(extract, m) for m in members)


def _pdk_cell(lib, pdk, cfg, gdstk):
    """Read the real cell layout from the PDK GDS and add it (with any sub-cells) to lib."""
    gds, _ = pdk_gds_files(cfg)
    src = gdstk.read_gds(gds, unit=lib.unit)
    name = f"gt2_6t_{pdk.cell}_{cfg.pdk.flavor}"
    by_name = {c.name: c for c in src.cells}
    if name not in by_name:
        raise KeyError(f"cell {name} not in {gds}")
    c = by_name[name]
    have = {x.name for x in lib.cells}
    for d in [c] + list(c.dependencies(True)):
        if d.name not in have:
            lib.add(d)
            have.add(d.name)
    bb = [p.bounding_box() for p in c.polygons if (p.layer, p.datatype) == (235, 250)]
    if bb:
        (x0, y0), (x1, y1) = bb[0]
        if abs(x0) > 1e-6 or abs(y0) > 1e-6 or abs(x1 - pdk.cell_w) > 1e-6 or abs(y1 - pdk.row_h) > 1e-6:
            print(f"warning: PDK cell {name} prBoundary {bb[0]} differs from the placement slot "
                  f"{pdk.cell_w} x {pdk.row_h} um used by the layout")
    return c


def _new_library(cfg):
    import gdstk
    # the GT2N GDS is on a 0.5 nm grid (precision 5e-10): keep it, or half-nm pin labels / shapes would be rounded
    return gdstk.Library(unit=1e-6, precision=5e-10 if use_pdk_gds(cfg) else 1e-9)

COL = {"vdd": "#c0392b", "vss": "#2462a8"}


def _cell_def(lib, pdk, gdstk, cfg=None):
    if use_pdk_gds(cfg):
        return _pdk_cell(lib, pdk, cfg, gdstk)
    c = lib.new_cell(f"CELL_{pdk.cell}")
    w, h = pdk.cell_w, pdk.row_h
    c.add(gdstk.rectangle((0, 0), (w, h), *LAYERS["OUTLINE"]))
    n = int(round(w / pdk.cpp))
    lg = 0.014
    for k in range(n):
        x = (k + 0.5) * pdk.cpp
        c.add(gdstk.rectangle((x - lg / 2, 0.016), (x + lg / 2, h - 0.016), *LAYERS["GATE"]))
    for pin, rects in pdk.pins.items():
        for (layer, x0, y0, x1, y1) in rects:
            if layer == "M1":
                c.add(gdstk.rectangle((x0, y0), (x1, y1), *LAYERS["M1"]))
                c.add(gdstk.Label(pin, ((x0 + x1) / 2, (y0 + y1) / 2), layer=LAYERS["TEXT"][0]))
    return c


def tile_cell(lib, geom, pdk, cfg, name=None, cell=None, circle_tol=0.004):
    """Add the tile of one template to lib (returns the gdstk.Cell)."""
    import gdstk
    cell = cell or _cell_def(lib, pdk, gdstk, cfg)
    LAYERS = layer_map(cfg, pdk_gds_files(cfg)[1] if use_pdk_gds(cfg) else None)
    T, h, w = geom.T, geom.h, geom.w
    t = geom.tmpl
    top = lib.new_cell(name or f"TILE_{t.name}")
    top.add(gdstk.rectangle((0, 0), (T, T), *LAYERS["TILE"]))
    # cells: one array reference per run of placed cells
    for r in range(geom.n_rows):
        k = geom.keep[r].astype(np.int8)
        d = np.diff(np.concatenate([[0], k, [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        flip = r % 2 == 1
        for a, b in zip(starts, ends):
            y = (r + 1) * h if flip else r * h
            top.add(gdstk.Reference(cell, (a * w, y), columns=int(b - a), rows=1, spacing=(w, h), x_reflection=flip))
    # BPR rails
    for p in range(geom.n_rows + 1):
        net = "vss" if p % 2 == 0 else "vdd"
        top.add(gdstk.rectangle((0, p * h - 0.016), (T, p * h + 0.016), *LAYERS[f"BPR_{net.upper()}"]))
    # nTSVs: one sub-cell per net (Mo slit along the rail + liner footprint + backside end + KOZ outline), referenced
    sl = t.slit
    slit_cells = {}
    for N in ("VDD", "VSS"):
        sc = lib.new_cell(f"NTSV_{N}_{t.name}")
        sc.add(gdstk.rectangle((-t.length / 2, -t.width / 2), (t.length / 2, t.width / 2), *LAYERS[f"NTSV_{N}"]))
        sc.add(gdstk.rectangle((-sl.l_out / 2, -sl.w_out / 2), (sl.l_out / 2, sl.w_out / 2), *LAYERS["NTSV_LINER"]))
        sc.add(gdstk.rectangle((-sl.l_bot / 2, -sl.w_bot / 2), (sl.l_bot / 2, sl.w_bot / 2), *LAYERS[f"NTSV_BOT_{N}"]))
        if t.koz_x > 0.005 and t.koz_y > 0.005:            # koz = "none": no keep-out drawn
            outer = gdstk.rectangle((-t.koz_x, -t.koz_y), (t.koz_x, t.koz_y))
            inner = gdstk.rectangle((-t.koz_x + 0.005, -t.koz_y + 0.005), (t.koz_x - 0.005, t.koz_y - 0.005))
            for poly in gdstk.boolean(outer, inner, "not", layer=LAYERS["KOZ"][0], datatype=LAYERS["KOZ"][1]):
                sc.add(poly)
        slit_cells[N] = sc
    for d in geom.tsvs():
        top.add(gdstk.Reference(slit_cells[d["net"].upper()], (d["x"], d["y"])))
    # BSM
    bw = cfg.bsm.width_um
    for net in ("vdd", "vss"):
        L = LAYERS[f"BSM_{net.upper()}"]
        if geom.bsm_dir == "y":
            for x in geom.x_tap[net]:
                top.add(gdstk.rectangle((x - bw / 2, 0), (x + bw / 2, T), *L))
        else:
            for p in geom.rails(net):
                top.add(gdstk.rectangle((0, p * h - bw / 2), (T, p * h + bw / 2), *L))
    gw, gyw = cfg.global_grid.x_width_um, cfg.global_grid.y_width_um
    for (y, net) in geom.grid_x:
        top.add(gdstk.rectangle((0, y - gw / 2), (T, y + gw / 2), *LAYERS[f"GRIDX_{net.upper()}"]))
    for (x, net) in geom.grid_y:
        top.add(gdstk.rectangle((x - gyw / 2, 0), (x + gyw / 2, T), *LAYERS[f"GRIDY_{net.upper()}"]))
    rb = min(10.0, cfg.package.bump_pitch_um / 5)                 # drawn bump radius (cosmetic)
    for (x, y, net) in geom.bumps:
        L = LAYERS[f"BUMP_{net.upper()}"]
        top.add(gdstk.ellipse((x, y), rb, tolerance=0.05, layer=L[0], datatype=L[1]))
        top.add(gdstk.Label(net.upper(), (x, y), layer=LAYERS["TEXT"][0]))
    top.add(gdstk.Label(f"{t.name}: pitch {t.pitch} um, Mo slit {t.width * 1e3:.0f} x {t.length * 1e3:.0f} nm along the rail, "
                        f"R_tsv {t.r_tsv:.2f} ohm, KOZ {2 * t.koz_x:.3f} x {2 * t.koz_y:.3f} um",
                        (0, T + 0.5), layer=LAYERS["TEXT"][0]))
    return top


def write_tile_gds(geom, pdk, cfg, path):
    lib = _new_library(cfg)
    tile_cell(lib, geom, pdk, cfg)
    lib.write_gds(path)
    return path


def write_domain_gds(geoms, assignment, pdk, cfg, der, path):
    """Whole domain: one tile cell per template used, referenced at every tile position."""
    import gdstk
    lib = _new_library(cfg)
    cell = _cell_def(lib, pdk, gdstk, cfg)
    used = sorted(set(np.asarray(assignment).ravel().tolist()))
    tc = {a: tile_cell(lib, geoms[a], pdk, cfg, cell=cell) for a in used}
    top = lib.new_cell("DOMAIN")
    n = len(assignment)
    for i in range(n):
        for j in range(n):
            top.add(gdstk.Reference(tc[int(assignment[i][j])], (j * der.tile_um, i * der.tile_um)))
    lib.write_gds(path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
def plot_tile(geom, cfg, ax=None, title=True):
    """Whole tile: nTSV columns with their KOZ band, BSM, global grid, bumps (cells and rails are too small to see)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    T = geom.T
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    ax.add_patch(Rectangle((0, 0), T, T, fc="#f4f3ef", ec="#52514e", lw=1))
    for (y, net) in geom.grid_x:
        ax.add_patch(Rectangle((0, y - cfg.global_grid.x_width_um / 2), T, cfg.global_grid.x_width_um, fc=COL[net], alpha=0.25, lw=0))
    for (x, net) in geom.grid_y:
        ax.add_patch(Rectangle((x - cfg.global_grid.y_width_um / 2, 0), cfg.global_grid.y_width_um, T, fc=COL[net], alpha=0.18, lw=0))
    for net in ("vdd", "vss"):
        for x in geom.x_tap[net]:
            ax.add_patch(Rectangle((x - geom.tmpl.koz_x, 0), 2 * geom.tmpl.koz_x, T, fc="#7a7a7a", alpha=0.35, lw=0))
            ax.plot([x, x], [0, T], color=COL[net], lw=0.8)
    for (x, y, net) in geom.bumps:
        ax.add_patch(Circle((x, y), T / 40, fc=COL[net], ec="k", lw=0.6))
    ax.set_xlim(-T * 0.02, T * 1.02); ax.set_ylim(-T * 0.02, T * 1.02); ax.set_aspect("equal")
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    if title:
        e = geom.extract()
        ax.set_title(f"{geom.tmpl.name}: {e['ntsv']:.0f} nTSVs, {e['cells']} cells "
                     f"({e['cell_loss_pct']:.1f} % lost to KOZ)", fontsize=9)
    return ax


def plot_zoom(geom, pdk, cfg, x0=None, width=None, rows=8, ax=None):
    """Zoom on one TSV column: cells (outline, gates, M1 pins), BPR rails, slit nTSVs, KOZ rectangles, BSM straps."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    from matplotlib.collections import PatchCollection
    h, w = geom.h, geom.w
    t = geom.tmpl
    width = width or max(2.0, 4 * t.koz_x + t.stagger + 0.8)
    x0 = geom.xc[0] - width / 2 if x0 is None else x0
    y0, y1 = h * 0, rows * h
    ax = ax or plt.subplots(figsize=(10, 10 * (y1 - y0) / width + 1))[1]
    k0, k1 = int(np.floor(x0 / w)), int(np.ceil((x0 + width) / w))
    cells, gates, pins, empty = [], [], [], []
    n_g = int(round(w / pdk.cpp))
    for r in range(rows):
        flip = r % 2 == 1
        for k in range(max(0, k0), min(geom.n_slots, k1)):
            if not geom.keep[r, k]:
                empty.append(Rectangle((k * w, r * h), w, h))
                continue
            cells.append(Rectangle((k * w, r * h), w, h))
            for g in range(n_g):
                gates.append(Rectangle((k * w + (g + 0.5) * pdk.cpp - 0.007, r * h + 0.016), 0.014, h - 0.032))
            for (layer, a, b, c, d) in pdk.pins.get("A", []) + pdk.pins.get("B", []) + pdk.pins.get("Y", []):
                yy0, yy1 = (h - d, h - b) if flip else (b, d)
                pins.append(Rectangle((k * w + a, r * h + yy0), c - a, yy1 - yy0))
    ax.add_collection(PatchCollection(empty, fc="none", ec="#c9c8c2", lw=0.3, ls=":"))
    ax.add_collection(PatchCollection(cells, fc="#e9e4d6", ec="#8a8578", lw=0.5))
    ax.add_collection(PatchCollection(gates, fc="#b8a04a", lw=0))
    ax.add_collection(PatchCollection(pins, fc="#6f9a6f", lw=0, alpha=0.9))
    for p in range(rows + 1):
        net = "vss" if p % 2 == 0 else "vdd"
        ax.add_patch(Rectangle((x0, p * h - 0.016), width, 0.032, fc=COL[net], lw=0, alpha=0.9))
    for net in ("vdd", "vss"):
        for x in geom.x_tap[net]:
            if x0 - 1 < x < x0 + width + 1 and geom.bsm_dir == "y":
                ax.add_patch(Rectangle((x - cfg.bsm.width_um / 2, y0), cfg.bsm.width_um, y1 - y0, fc=COL[net], alpha=0.12, lw=0))
    for d in geom.tsvs():
        if x0 - 1 < d["x"] < x0 + width + 1 and d["y"] <= y1 + t.koz_y:
            ax.add_patch(Rectangle((d["x"] - t.koz_x, d["y"] - t.koz_y), 2 * t.koz_x, 2 * t.koz_y, fc="none", ec="#52514e",
                                   lw=0.8, ls="--"))
            ax.add_patch(Rectangle((d["x"] - t.length / 2, d["y"] - t.width / 2), t.length, t.width, fc=COL[d["net"]], ec="k",
                                   lw=0.6, alpha=0.85))
    ax.set_xlim(x0, x0 + width); ax.set_ylim(y0 - 0.05, y1 + 0.05); ax.set_aspect("equal")
    ax.set_xlabel("x (um)"); ax.set_ylabel("y (um)")
    ax.set_title(f"{t.name}: zoom on TSV column 0 (rows 0-{rows - 1}).  Red = Vdd, blue = Vss; dashed = KOZ; "
                 f"dotted = slot left empty", fontsize=9)
    return ax
