"""
geometry.py -- abstract layout of one tile for one template, and the extraction that turns it into numbers.

Coordinates: tile-local, um, origin at the lower-left corner, 0 <= x, y <= T.
  rails     BPR rail p at y = p*h, p = 0 .. n_rows.  Even p = Vss, odd p = Vdd (GT2N LEF: vss at the cell bottom).
            Rails 0 and n_rows lie ON the tile edge and are shared with the tile below / above: this tile owns half of
            each (2x resistance, half of each nTSV on them).  Along x the rails are cut at the tile edge (x = 0, T), which
            is the midpoint between two TSV columns, so with identical neighbours no current crosses it (exact by symmetry).
  rows      row r sits between rail r and r+1 (odd rows are flipped, so the Vdd rail is always a shared odd rail).
  slots     one cell type everywhere: cell k of every row spans [k*w, (k+1)*w].  A cell is placed in every slot whose
            rectangle does not overlap any keep-out rectangle (KOZ) of any slit nTSV (also the nTSVs of the
            neighbouring tiles, assumed to use the same template).
  columns   TSV column j at x_c = (j + 1/2) P.  Vdd nTSVs at x_c - s/2 on every Vdd rail, Vss nTSVs at x_c + s/2 on every
            Vss rail.  Each nTSV is a slit (w x l) centred there, long axis along its rail (Zhao et al., TED 2024).
  regions   region j of a row = the cells between TSV column j-1 and j (region 0 and region n_col are the half regions at
            the tile edges).  A full region has 4 ports (Vdd and Vss rail at both columns), an edge region 2.
  BSM       direction "y": one strap per column and net, along y, through all the nTSVs of that net in the column.
            direction "x": one line under every rail, along x, through the nTSVs of that rail.
  grid      template-independent global backside grid: x-straps at y = (k + 1/2) G, y-straps at x = (k + 1/2) G, nets
            alternate (k even = Vdd).  Ports at both ends of every strap (tile edges) and at the bumps.
  bumps     checkerboard at the bump pitch B (Vdd where i + j is even), each snapped to the nearest crossing of a Vdd (Vss)
            x-strap and a Vdd (Vss) y-strap.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

NETS = ("vdd", "vss")


def rail_net(p):
    return "vss" if p % 2 == 0 else "vdd"


@dataclass
class TileGeometry:
    T: float
    h: float
    w: float
    n_rows: int
    n_slots: int
    tmpl: object
    xc: np.ndarray                         # TSV column centres
    x_tap: dict                            # net -> x of that net's nTSVs in every column
    keep: np.ndarray                       # (n_rows, n_slots) bool, cell placed
    region_of_slot: np.ndarray             # (n_slots,) region index 0 .. n_col
    grid_x: list                           # [(y, net)] global x-straps
    grid_y: list                           # [(x, net)] global y-straps
    bumps: list                            # [(x, y, net)]
    bsm_dir: str
    koz_slots: np.ndarray = field(repr=False, default=None)   # (n_rows, n_slots) bool, blocked by KOZ

    # ------------------------------------------------------------------------------------------------------
    @property
    def n_col(self):
        return len(self.xc)

    def slot_x(self, k):
        return (np.asarray(k) + 0.5) * self.w

    def rails(self, net):
        p = np.arange(self.n_rows + 1)
        return p[(p % 2 == 1) if net == "vdd" else (p % 2 == 0)]

    def rail_share(self, p):
        """1 for an inner rail, 2 for a rail on the tile edge (this tile owns half of it)."""
        return 2.0 if p in (0, self.n_rows) else 1.0

    def tsvs(self):
        """List of dicts: x, y, net, rail, col, weight (0.5 for the halves on edge rails)."""
        out = []
        for net in NETS:
            for p in self.rails(net):
                for j, x in enumerate(self.x_tap[net]):
                    out.append(dict(x=float(x), y=p * self.h, net=net, rail=int(p), col=j, weight=1.0 / self.rail_share(p)))
        return out

    def rows_of_rail(self, p):
        """Rows (inside this tile) whose cells hang on rail p."""
        return [r for r in (p - 1, p) if 0 <= r < self.n_rows]

    def net_rail_of_row(self, r):
        """(vdd rail, vss rail) of row r."""
        return (r, r + 1) if r % 2 == 1 else (r + 1, r)

    # ------------------------------------------------------------------------------------------------------
    def extract(self):
        """Numbers from the drawn geometry: cells, KOZ, TSVs, wire lengths, regions."""
        t = self.tmpl
        n_sites = self.n_rows * self.n_slots
        n_cells = int(self.keep.sum())
        tsv = self.tsvs()
        n_tsv = sum(d["weight"] for d in tsv)
        n_vdd = sum(d["weight"] for d in tsv if d["net"] == "vdd")
        # BPR: every rail across the tile (edge rails count half: shared with the neighbour)
        n_rails_eq = (self.n_rows + 1) - 1.0
        bpr_len = n_rails_eq * self.T
        seg_full = t.pitch
        seg_edge = {n: (float(self.x_tap[n][0]), float(self.T - self.x_tap[n][-1])) for n in NETS}
        if self.bsm_dir == "y":
            n_bsm, bsm_len = 2 * self.n_col, 2 * self.n_col * self.T
        else:
            n_bsm, bsm_len = self.n_rows + 1, n_rails_eq * self.T
        # cells per region (per row)
        reg = np.zeros((self.n_rows, self.n_col + 1), int)
        for j in range(self.n_col + 1):
            reg[:, j] = self.keep[:, self.region_of_slot == j].sum(1)
        blocked = int(self.koz_slots.sum())
        return dict(
            template=t.name, pitch_um=t.pitch, slit_width_um=t.width, slit_length_um=t.length, r_tsv_ohm=t.r_tsv,
            koz_x_um=t.koz_x, koz_y_um=t.koz_y,
            stagger_um=t.stagger,
            tile_um=self.T, rows=self.n_rows, slots_per_row=self.n_slots, sites=n_sites, cells=n_cells,
            cell_loss_pct=100.0 * (n_sites - n_cells) / n_sites,
            koz_blocked_slots=blocked, koz_blocked_area_um2=blocked * self.w * self.h,
            koz_rect_area_um2=n_tsv * 4 * t.koz_x * t.koz_y,
            ntsv=n_tsv, ntsv_vdd=n_vdd, ntsv_vss=n_tsv - n_vdd, tsv_columns=self.n_col,
            bpr_rails=n_rails_eq, bpr_length_um=bpr_len, bpr_segment_um=seg_full, bpr_edge_segments_um=seg_edge,
            bpr_segments=int((self.n_rows + 1) * (self.n_col + 1)),
            bsm_direction=self.bsm_dir, bsm_straps=n_bsm, bsm_length_um=bsm_len,
            grid_x_straps=len(self.grid_x), grid_y_straps=len(self.grid_y),
            grid_length_um=(len(self.grid_x) + len(self.grid_y)) * self.T,
            bumps=len(self.bumps), regions_per_row=self.n_col + 1,
            cells_per_full_region=(int(reg[:, 1:-1].min()), int(reg[:, 1:-1].max())) if self.n_col > 1 else None,
            cells_per_edge_region=(int(reg[:, [0, -1]].min()), int(reg[:, [0, -1]].max())),
            cells_per_region=reg,
        )

    def region_table(self, rows=(0, 1)):
        """Which cells sit between which nTSVs: one line per region of the given rows."""
        out = []
        for r in rows:
            pa, pb = self.net_rail_of_row(r)
            for j in range(self.n_col + 1):
                ks = np.where((self.region_of_slot == j) & self.keep[r])[0]
                L = {n: (self.x_tap[n][j - 1] if j > 0 else None) for n in NETS}
                R = {n: (self.x_tap[n][j] if j < self.n_col else None) for n in NETS}
                out.append(dict(row=r, region=j, vdd_rail=pa, vss_rail=pb,
                                vdd_tsv_left=L["vdd"], vdd_tsv_right=R["vdd"], vss_tsv_left=L["vss"], vss_tsv_right=R["vss"],
                                cells=len(ks), first_slot=int(ks[0]) if len(ks) else None,
                                last_slot=int(ks[-1]) if len(ks) else None,
                                ports=("aL bL " if j > 0 else "") + ("aR bR" if j < self.n_col else "")))
        return out


# ------------------------------------------------------------------------------------------------------------
def _koz_mask(n_rows, n_slots, h, w, T, P, x_tap, kx, ky):
    """Slots whose cell rectangle overlaps a keep-out rectangle (half-widths kx along the rail, ky across it, centred on
    the slit, which sits on its rail).  nTSVs of neighbouring tiles (same template) included."""
    blocked = np.zeros((n_rows, n_slots + 1), np.int32)           # difference array per row
    m = int(math.ceil(ky / h)) + 1
    eps = 1e-9
    xt = {n: np.concatenate([x_tap[n] - T, x_tap[n], x_tap[n] + T]) for n in NETS}
    for r in range(n_rows):
        y0, y1 = r * h, (r + 1) * h
        for p in range(r - m, r + 2 + m):
            yp = p * h
            dy = max(0.0, y0 - yp, yp - y1)
            if dy >= ky - 1e-12:
                continue
            x = xt[rail_net(p)]
            lo = np.floor((x - kx) / w + eps).astype(int)            # first slot whose right edge > x - kx
            hi = np.ceil((x + kx) / w - eps).astype(int)             # one past the last slot whose left edge < x + kx
            lo = np.clip(lo, 0, n_slots); hi = np.clip(hi, 0, n_slots)
            ok = hi > lo
            np.add.at(blocked[r], lo[ok], 1)
            np.add.at(blocked[r], hi[ok], -1)
    return np.cumsum(blocked, axis=1)[:, :n_slots] > 0


def build_geometry(der, tmpl, cfg):
    T, h, w = der.tile_um, der.row_h, der.slot_w
    n_rows, n_slots = der.n_rows, der.n_slots
    P = tmpl.pitch
    n_col = int(round(T / P))
    xc = (np.arange(n_col) + 0.5) * P
    x_tap = {"vdd": xc - tmpl.stagger / 2, "vss": xc + tmpl.stagger / 2}
    koz = _koz_mask(n_rows, n_slots, h, w, T, P, x_tap, tmpl.koz_x, tmpl.koz_y)
    keep = ~koz
    xs = (np.arange(n_slots) + 0.5) * w
    region = np.searchsorted(xc, xs)                              # 0 .. n_col
    G = der.grid_pitch
    ng = int(round(T / G))
    grid_x = [((k + 0.5) * G, "vdd" if k % 2 == 0 else "vss") for k in range(ng)]
    grid_y = [((k + 0.5) * G, "vdd" if k % 2 == 0 else "vss") for k in range(ng)]
    B = der.bump_pitch
    nb = int(round(T / B))
    bumps = []
    for i in range(nb):
        for j in range(nb):
            net = "vdd" if (i + j) % 2 == 0 else "vss"
            bx, by = (j + 0.5) * B, (i + 0.5) * B
            gx = min((c for c, n in grid_y if n == net), key=lambda c: (abs(c - bx), c))
            gy = min((c for c, n in grid_x if n == net), key=lambda c: (abs(c - by), c))
            if (gx, gy, net) not in bumps:
                bumps.append((gx, gy, net))
    return TileGeometry(T, h, w, n_rows, n_slots, tmpl, xc, x_tap, keep, region, grid_x, grid_y, bumps,
                        cfg.bsm.direction, koz)
