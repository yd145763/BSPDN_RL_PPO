"""Figures of step 3: cross-sections (every layer + heat sink), FEOL tile maps, vertical profiles, heat split FEM vs RC."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stack as st

FIG = os.path.join(HERE, "figs")
CASES = ["lidded_h10", "lidded_rext20", "lidless_h10", "lidless_rext20"]
TITLE = {"lidded_h10": "Lidded, board h = 10 W/m²K", "lidded_rext20": "Lidded, board R_ext = 20 K/W",
         "lidless_h10": "Lidless, board h = 10 W/m²K", "lidless_rext20": "Lidless, board R_ext = 20 K/W"}


def material_mask(variant, x, zc, L):
    """True where there is solid (not cavity air) on the y = y_slice line, for element centres x (1-D) and zc."""
    X, Z = np.meshgrid(x, zc, indexing="ij")
    solid = np.zeros_like(X, bool)
    for l in L:
        m = (Z > l["z0"]) & (Z < l["z1"])
        solid |= m & (np.abs(X) <= l["half"])
    if variant == "lidded":
        c4 = next(l for l in L if l["name"].startswith("C4")); lid = next(l for l in L if l["name"] == "Cu lid")
        solid |= (np.abs(X) >= st.LEG_IN) & (np.abs(X) <= st.SUB_HALF) & (Z > c4["z0"]) & (Z < lid["z0"])
    return solid


def stretch(z, zb):
    """Map z to 'layer index' coordinates: layer k occupies [k, k+1]."""
    k = np.clip(np.searchsorted(zb, z, side="right") - 1, 0, len(zb) - 2)
    return k + (z - zb[k]) / (zb[k + 1] - zb[k])


def cross_sections(R):
    fig, axs = plt.subplots(2, 2, figsize=(19, 13))
    fig.subplots_adjust(wspace=0.55, hspace=0.3)
    for ax, c in zip(axs.ravel(), CASES):
        norm = Normalize(st.T_AMB, R[c]["T_feol_max_C"])
        d = np.load(os.path.join(HERE, "out", f"package_T_{c}.npz"))
        x, z, G, zb, names = d["x"], d["z"], d["G"], d["zb"], d["names"]
        r = R[c]
        i, j = r["hottest_tile"]
        yh = (i + 0.5) * 100.8 - st.DIE_HALF
        iy = np.argmin(np.abs(x - yh))
        S = G[:, iy, :]
        zs = stretch(z, zb)
        X, Z = np.meshgrid(x / 1000, zs, indexing="ij")
        pc = ax.pcolormesh(X, Z, S, shading="gouraud", cmap="inferno", norm=norm)
        L = st.build(c.split("_")[0])
        xc = 0.5 * (x[1:] + x[:-1]); zc = 0.5 * (z[1:] + z[:-1])
        solid = material_mask(c.split("_")[0], xc, zc, L)
        Xc, Zc = np.meshgrid(xc / 1000, stretch(zc, zb), indexing="ij")
        air = np.ma.masked_where(solid, np.ones_like(Xc))
        ax.pcolormesh(np.meshgrid(x / 1000, zs, indexing="ij")[0], np.meshgrid(x / 1000, zs, indexing="ij")[1], air,
                      cmap="Greys", vmin=0, vmax=3, shading="flat")
        for k in range(len(zb)):
            ax.axhline(k, color="white", lw=0.3, alpha=0.6)
        ax.set_yticks(np.arange(len(names)) + 0.5)
        ax.set_yticklabels([f"{n}  ({(zb[k + 1] - zb[k]):.3g} µm)" for k, n in enumerate(names)], fontsize=7.5)
        ax.set_xlabel("x (mm), slice through the hottest tile")
        ax.set_title(f"{TITLE[c]}\nFEOL max {r['T_feol_max_C']:.1f} °C, mean {r['T_feol_mean_C']:.1f} °C; "
                     f"to sink {100 * r['flows_W']['sink'] / r['P_in_W']:.1f} %, to board {100 * r['flows_W']['board'] / r['P_in_W']:.1f} %",
                     fontsize=10, loc="left")
        ax.set_xlim(-3.0, 3.0)
        fig.colorbar(pc, ax=ax, shrink=0.9, label="T (°C)", pad=0.02)
    fig.text(0.01, 0.005, "Every layer drawn with the same height (true thicknesses in the labels). Grey = cavity air. Each panel has its own colour scale. "
             "'To sink' includes the heat that goes down into the substrate and back up through the lid feet (lidded) or the air gap (lidless). "
             "Ambient 25 °C on the sink top (R_ca 0.3 K/W) and below the substrate.", fontsize=9)
    fig.savefig(os.path.join(FIG, "cross_sections.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def cross_section_zoom(R, case="lidded_h10"):
    """True-scale z around the die: from the interposer to the TIM, all x across the die."""
    d = np.load(os.path.join(HERE, "out", f"package_T_{case}.npz"))
    x, z, G, zb, names = d["x"], d["z"], d["G"], d["zb"], d["names"]
    r = R[case]; i, j = r["hottest_tile"]
    iy = np.argmin(np.abs(x - ((i + 0.5) * 100.8 - st.DIE_HALF)))
    fig, ax = plt.subplots(figsize=(12, 5))
    S = G[:, iy, :]
    k0 = list(names).index("Si interposer (IVR)"); k1 = list(names).index("TIM1" if "lidded" in case else "TIM") + 1
    m = (z >= zb[k0] - 1e-9) & (z <= zb[k1] + 1e-9)
    mx = np.abs(x) <= 700
    zs = stretch(z[m], zb)
    X, Z = np.meshgrid(x[mx] / 1000, zs, indexing="ij")
    pc = ax.pcolormesh(X, Z, S[np.ix_(mx, m)], shading="gouraud", cmap="inferno")
    ax.set_yticks(np.arange(k0, k1) + 0.5); ax.set_yticklabels([names[k] for k in range(k0, k1)], fontsize=8)
    for k in range(k0, k1 + 1):
        ax.axhline(k, color="white", lw=0.3)
    ax.axvline(-st.DIE_HALF / 1000, color="cyan", lw=0.6, ls="--"); ax.axvline(st.DIE_HALF / 1000, color="cyan", lw=0.6, ls="--")
    ax.set_xlabel("x (mm)"); ax.set_title(f"{TITLE[case]}: die region (layers drawn equal height)", loc="left")
    fig.colorbar(pc, label="T (°C)")
    fig.savefig(os.path.join(FIG, f"cross_section_die_{case}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def tile_maps(R):
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, c in zip(axs, CASES):
        Tt = np.array(R[c]["T_tile_feol_C"])
        im = ax.imshow(Tt, origin="lower", cmap="inferno", extent=[0, 1.008, 0, 1.008])
        ax.set_title(f"{TITLE[c]}\nFEOL tile mean, {Tt.min():.1f}–{Tt.max():.1f} °C", fontsize=9)
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(FIG, "feol_tile_maps.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def profiles(R):
    fig, axs = plt.subplots(1, 2, figsize=(16, 7)); fig.subplots_adjust(wspace=0.4)
    for ax, var in zip(axs, ("lidded", "lidless")):
        for c, col in zip(CASES, ["C0", "C1", "C2", "C3"]):
            if not c.startswith(var):
                continue
            d = np.load(os.path.join(HERE, "out", f"package_T_{c}.npz"))
            x, z, G, zb, names = d["x"], d["z"], d["G"], d["zb"], d["names"]
            i, j = R[c]["hottest_tile"]
            ix = np.argmin(np.abs(x - ((j + 0.5) * 100.8 - st.DIE_HALF))); iy = np.argmin(np.abs(x - ((i + 0.5) * 100.8 - st.DIE_HALF)))
            ax.plot(G[ix, iy, :], stretch(z, zb), color=col, label=f"{TITLE[c]} (FEM, hottest tile)")
            kf = list(names).index("Logic FEOL + BPR")
            ax.plot(R[c]["rc"]["T_feol_mean_C"], kf + 0.5, "o", color=col, mfc="none", ms=9)
            ax.plot(R[c]["T_feol_mean_C"], kf + 0.5, "s", color=col, ms=5)
        ax.set_yticks(np.arange(len(names) + 1)); ax.set_yticklabels([""] * (len(names) + 1))
        for k, n in enumerate(names):
            ax.text(ax.get_xlim()[0] if False else 0, k + 0.5, "", fontsize=1)
        ax.set_yticks(np.arange(len(names)) + 0.5, minor=True); ax.set_yticklabels(names, minor=True, fontsize=8)
        ax.tick_params(axis="y", which="minor", length=0)
        ax.grid(axis="y", which="major", alpha=0.4); ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel("T (°C)")
        ax.set_title(f"{var.capitalize()}: vertical profile through the hottest tile\n"
                     "(layers drawn equal height)  ■ FEM FEOL mean over the die  ○ RC model FEOL mean", fontsize=10, loc="left")
        ax.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG, "vertical_profiles.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def split_bars(R):
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    lab = [TITLE[c].replace(", ", "\n") for c in CASES]
    w = 0.38
    xs = np.arange(len(CASES))
    for k, (key, nm) in enumerate((("sink", "to heat sink"), ("board", "to board"), ("lid_feet", "via lid feet (part of 'to sink')"))):
        fem = [R[c]["flows_W"][key] / R[c]["P_in_W"] * 100 for c in CASES]
        rcv = [R[c]["rc"]["Q_W"][key] / R[c]["P_in_W"] * 100 for c in CASES]
        axs[0].bar(xs + (k - 1) * 0.27, fem, 0.25, label=f"FEM {nm}", color=f"C{k}")
        axs[0].plot(xs + (k - 1) * 0.27, rcv, "k_", ms=18, mew=2)
    axs[0].set_xticks(xs); axs[0].set_xticklabels(lab, fontsize=8); axs[0].set_ylabel("% of the 0.539 W")
    axs[0].set_title("Heat split (bars FEM, black ticks RC model)", loc="left"); axs[0].legend(fontsize=8)
    fe = [R[c]["T_feol_mean_C"] for c in CASES]; fm = [R[c]["T_feol_max_C"] for c in CASES]; rr = [R[c]["rc"]["T_feol_mean_C"] for c in CASES]
    axs[1].bar(xs - w / 2, fe, w * 0.9, label="FEM FEOL mean"); axs[1].bar(xs + w / 2, rr, w * 0.9, label="RC FEOL mean")
    axs[1].plot(xs - w / 2, fm, "rv", label="FEM FEOL max")
    for x_, a, b in zip(xs, fe, rr):
        axs[1].text(x_, max(a, b) + 0.5, f"{(b - a):+.1f} K", ha="center", fontsize=8)
    axs[1].set_xticks(xs); axs[1].set_xticklabels(lab, fontsize=8); axs[1].set_ylabel("T (°C)"); axs[1].set_ylim(20, None)
    axs[1].set_title("FEOL temperature: FEM vs RC", loc="left"); axs[1].legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "fem_vs_rc.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def power_fig():
    P = np.load(os.path.join(HERE, "out", "power_layers.npz"))
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
    items = [("cells", "Cells (FEOL), mW"), ("rail", "BPR rails + VBPR (FEOL), µW"), ("ntsv", "nTSVs (thinned Si), µW"),
             ("bsm", "BSM + vias + grid (BSM layer), µW")]
    for ax, (k, t) in zip(axs, items):
        v = P[k] + (P["vbpr"] if k == "rail" else 0) + ((P["via_bsm_grid"] + P["grid"]) if k == "bsm" else 0)
        im = ax.imshow(v * (1e3 if k == "cells" else 1e6), origin="lower", cmap="viridis", extent=[0, 1.008, 0, 1.008])
        ax.set_title(f"{t}\nsum {v.sum() * 1e3:.3g} mW", fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(FIG, "power_layers.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    R = json.load(open(os.path.join(HERE, "out", "package_results.json")))
    power_fig(); cross_sections(R); cross_section_zoom(R, "lidded_h10"); cross_section_zoom(R, "lidless_h10"); tile_maps(R); profiles(R); split_bars(R)
    print("ok")
