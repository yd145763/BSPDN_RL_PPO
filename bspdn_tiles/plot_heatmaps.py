"""Heatmaps of effective resistance, power consumption and PDN dissipation at every level (data: run_heatmaps.py).
usage: python plot_heatmaps.py -> out/figs/heatmap_cell.png, heatmap_region.png, heatmap_tile.png, heatmap_chip.png"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
CMAP_R, CMAP_P, CMAP_L = "viridis", "cividis", "magma"


def cbar(fig, ax, im, label):
    c = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    c.set_label(label, fontsize=8); c.ax.tick_params(labelsize=7)



def plot(out_dir=os.path.join(HERE, "out")):
    """Draws the four figures from out_dir/heatmaps.npz; returns their paths."""
    d = np.load(os.path.join(out_dir, "heatmaps.npz"))
    S = json.load(open(os.path.join(out_dir, "heatmaps.json")))
    FIG = os.path.join(out_dir, "figs"); os.makedirs(FIG, exist_ok=True)
    T, h, w = float(d["tile_um"]), float(d["row_h"]), float(d["slot_w"])
    i0, j0 = d["worst_tile"]


    # ---- cell level --------------------------------------------------------------------------------------------------
    r0, k0 = d["patch_origin"]
    nr, ns = d["cell_R"].shape
    x0, x1 = k0 * w, (k0 + ns) * w
    y0, y1 = r0 * h, (r0 + nr) * h
    ext = [x0, x1, y0, y1]
    fig, axs = plt.subplots(4, 1, figsize=(10, 8.6), sharex=True)
    panels = [(d["cell_R"], "R_eff to the supply (ohm)", CMAP_R, "a) effective resistance of each cell, whole path to the supply"),
              (d["cell_Rin"], "R inside the region (ohm)", CMAP_R, "b) the part inside the region: 2 VBPRs + BPR rail to the nTSV taps"),
              (d["cell_P"] * 1e9, "P consumed (nW)", CMAP_P, "c) power consumed by each cell (I x V at its pins)"),
              (d["cell_L"] * 1e12, "PDN loss (pW)", CMAP_L, "d) PDN dissipation caused by each cell (I x drop)")]
    for ax, (z, lab, cm, title) in zip(axs, panels):
        im = ax.imshow(z, origin="lower", extent=ext, aspect="auto", cmap=cm, interpolation="nearest")
        cbar(fig, ax, im, lab)
        for xt in d["tsv_x"]:
            if x0 <= xt <= x1:
                ax.axvline(xt, color="w", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9, loc="left"); ax.set_ylabel("y (um)", fontsize=8); ax.tick_params(labelsize=7)
    axs[-1].set_xlabel("x in the tile (um); the white gaps are the TSV columns (cell sites removed by the nTSV keep-out)", fontsize=8)
    fig.suptitle(f"Cell level: {nr} rows x {ns} cells of the worst tile ({S['template']}, tile {i0},{j0}), around its worst cell",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "heatmap_cell.png"), dpi=140); plt.close(fig)

    # ---- region level ------------------------------------------------------------------------------------------------
    xs = np.concatenate([[0.0], d["tsv_x"], [T]])
    ys = np.arange(d["R_reg"].shape[0] + 1) * h
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    panels = [(d["R_reg"], "R_eff (ohm)", CMAP_R, "a) effective resistance of each region"),
              (d["P_reg"] * 1e6, "P consumed (uW)", CMAP_P, "b) power consumed by each region"),
              (d["L_reg"] * 1e9, "PDN loss (nW)", CMAP_L, "c) PDN dissipation caused by each region")]
    for ax, (z, lab, cm, title) in zip(axs, panels):
        im = ax.pcolormesh(xs, ys, z, cmap=cm, shading="flat")
        cbar(fig, ax, im, lab)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("x (um); one column = one region (between two TSV columns)", fontsize=8)
        ax.set_ylabel("y (um); one line = one row", fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle(f"Region level: every region of the worst tile ({S['template']}, tile {i0},{j0})", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "heatmap_region.png"), dpi=140); plt.close(fig)

    # ---- tile level --------------------------------------------------------------------------------------------------
    n = d["R_tile"].shape[0]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    panels = [(d["R_tile"] * 1e3, "R_eff (mohm)", CMAP_R, "a) effective resistance of each tile"),
              (d["P_tile"] * 1e3, "P consumed (mW)", CMAP_P, "b) power consumed by each tile"),
              (d["L_tile"] * 1e6, "PDN loss (uW)", CMAP_L, "c) PDN dissipation caused by each tile")]
    for ax, (z, lab, cm, title) in zip(axs, panels):
        im = ax.imshow(z, origin="lower", cmap=cm, extent=[0, n * T / 1e3, 0, n * T / 1e3])
        cbar(fig, ax, im, lab)
        for i in range(n):
            for j in range(n):
                ax.text((j + 0.5) * T / 1e3, (i + 0.5) * T / 1e3, f"{z[i, j]:.0f}" if z[i, j] >= 10 else f"{z[i, j]:.1f}",
                        ha="center", va="center", fontsize=5.5, color="w" if z[i, j] < 0.6 * np.nanmax(z) else "k")
        ax.set_title(title, fontsize=9, loc="left"); ax.set_xlabel("x (mm)", fontsize=8); ax.set_ylabel("y (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Tile level: every tile of the 10 x 10 chip (greedy-repair design)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "heatmap_tile.png"), dpi=140); plt.close(fig)

    # ---- chip level --------------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(13, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8])
    xy = d["bump_xy"] / 1e3
    for k, (z, lab, cm, title) in enumerate([(d["i_bump"] * 1e3, "bump current (mA)", CMAP_P, "a) current through each bump"),
                                             (d["loss_bump"] * 1e6, "I^2 R in the bump (uW)", CMAP_L, "b) dissipation in each bump")]):
        ax = fig.add_subplot(gs[k])
        v = d["bump_vdd"]
        im = ax.scatter(xy[v, 0], xy[v, 1], c=z[v], cmap=cm, marker="s", s=22, vmin=z.min(), vmax=z.max(), label="Vdd bump")
        ax.scatter(xy[~v, 0], xy[~v, 1], c=z[~v], cmap=cm, marker="o", s=22, vmin=z.min(), vmax=z.max(), label="Vss bump")
        cbar(fig, ax, im, lab)
        ax.set_xlim(0, n * T / 1e3); ax.set_ylim(0, n * T / 1e3); ax.set_aspect("equal")
        ax.set_title(title, fontsize=9, loc="left"); ax.set_ylabel("y (mm)", fontsize=8)
        ax.tick_params(labelsize=7); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, markerscale=0.8, frameon=False)
    ax = fig.add_subplot(gs[2])
    parts = [("on-die\n(rails, VBPR, nTSV,\nBSM, grid)", S["loss_on_die_mW"]), ("bumps", S["loss_bumps_mW"]), ("package", S["loss_pkg_mW"])]
    b = ax.bar([p[0] for p in parts], [p[1] for p in parts], color=["#5b5b8f", "#c0703a", "#8f8f5b"])
    ax.bar_label(b, fmt="%.2f mW", fontsize=7)
    ax.set_ylabel("PDN dissipation (mW)", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title(f"c) where the {S['loss_total_mW']:.1f} mW of PDN loss goes\n(cells consume {S['P_cells_W'] * 1e3:.0f} mW)",
                 fontsize=9, loc="left")
    fig.suptitle("Chip level: bumps and package", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "heatmap_chip.png"), dpi=140); plt.close(fig)
    return [os.path.join(FIG, f"heatmap_{k}.png") for k in ("cell", "region", "tile", "chip")]


if __name__ == "__main__":
    print("written", plot())
