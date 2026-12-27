"""Step 4 driver - global -> tile -> region -> cell at three spots of the lidded (h = 10) package, and the hottest spot of
the lidless one.  Cut-distance and energy-balance checks at every level.  -> out/submodels.json, figs/submodel_*.png"""
import os, sys, json, time, gc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stack as st, fem_package as fp, submodel as sm

TILES = os.path.join(os.path.dirname(HERE), "bspdn_tiles")


def geom_info():
    sys.path.insert(0, TILES)
    from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg
    cfg = bc.load_config(os.path.join(TILES, "config.toml"), **{"pdk.extract_to": os.environ.get("PDK_EXTRACT", "/tmp/_pdk")})
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tl = bt.make_templates(cfg, pdk, der)
    out = {}
    for t in tl:
        g = bg.build_geometry(der, t, cfg)
        out[t.name] = bt.thermal_geom(cfg, t, g)
    return out


class PK:
    def __init__(self, case):
        d = np.load(os.path.join(HERE, "out", f"package_T_{case}.npz"))
        self.L = st.build(case.split("_")[0]); self.x = d["x"]; self.z = d["z"]; self.G = d["G"]


def spots(R):
    Tt = np.array(R["lidded_h10"]["T_tile_feol_C"])
    hot = tuple(int(v) for v in np.unravel_index(np.argmax(Tt), Tt.shape))
    med = np.median(Tt)
    inner = [(i, j) for i in range(1, 9) for j in range(1, 9)]
    typ = min(inner, key=lambda ij: abs(Tt[ij] - med))
    edge = [(i, j) for i in range(10) for j in range(10) if i in (0, 9) or j in (0, 9)]
    edg = max(edge, key=lambda ij: Tt[ij])
    return dict(hottest=hot, typical=typ, edge=edg)


def main(only=None):
    R = json.load(open(os.path.join(HERE, "out", "package_results.json")))
    P = fp.load_power(); src = fp.layer_sources(P)
    H = np.load(os.path.join(TILES, "out", "heatmaps.npz"))
    A = P["A"]
    GI = geom_info()
    names = list(GI)                      # the template list of bspdn_tiles (pitch x slit size), in its index order
    ke = st.load_keff()
    S = spots(R)
    fn = os.path.join(HERE, "out", "submodels.json")
    out = json.load(open(fn)) if (only and os.path.exists(fn)) else dict(levels={})
    out["spots"] = {k: list(v) for k, v in S.items()}
    runs = [("lidded_h10", k) for k in ("hottest", "typical", "edge")] + [("lidless_h10", "hottest")]
    for case, spot in runs:
        if only and f"{case}/{spot}" != only:
            continue
        t0 = time.time()
        pk = PK(case)
        tile = S[spot]
        geom = GI[names[A[tile]]]
        preg = (H["P_reg"], np.r_[0.0, H["tsv_x"], 100.8]) if tuple(H["worst_tile"]) == tile else None
        key = f"{case}/{spot}"
        res = dict(tile=list(tile), template=names[A[tile]])
        # ---- tile level, cut-distance study ----
        tl = []
        for halo in (0.0, 25.0, 50.0):
            loc, s = sm.tile_level(pk, pk.G, P, src, tile, halo, preg)
            tl.append(s)
        tile_loc = loc                                                   # halo 50 um is the one passed down
        res["tile"] = tl
        hx, hy = tl[-1]["hot_xy_um"]
        # ---- region level (hottest + typical only) ----
        if spot in ("hottest", "typical"):
            xc = np.array(geom["xc"])
            col = int(np.clip(np.searchsorted(xc, hx) - 1, 0, len(xc) - 2))
            row_c = int(np.clip(round(hy / sm.ROW), 16, 700 - 16))
            if preg is not None:
                g = col + 1
                rows = slice(row_c - 8, row_c + 8)
                scale = P["cells"][tile] / np.nansum(H["P_reg"])
                preg_val = np.nanmean(H["P_reg"][rows, g]) * scale / (12.6 * sm.ROW)
            else:
                preg_val = None
            rl = []
            for hxl, hyl in ((1.26, 0.576), (1.89, 0.864)):
                rloc, s = sm.region_level(pk, tile_loc, P, src, tile, col, row_c, hxl, hyl, geom=geom, ke=ke, preg_val=preg_val)
                rl.append(s)
                if hxl == 1.26:
                    reg_keep = rloc
                print(key, "region", s, f"{time.time() - t0:.0f}s", flush=True)
            res["region"] = rl
            # ---- cell level ----
            cx, cy = rl[0]["hot_xy_tile_um"]
            Pc = P["cells"][tile] / P["ncell"][tile]
            cl = []
            for nx in (3, 5):
                cloc, s = sm.cell_level(pk, reg_keep, P, tile, (cx, cy), n_x=nx, n_y=3, P_cell=Pc)
                cl.append(s)
                print(key, "cell", s, f"{time.time() - t0:.0f}s", flush=True)
                if nx == 3:
                    plot_cell(cloc, key, tile)
                del cloc; gc.collect()
            res["cell"] = cl
            plot_region(reg_keep, key, tile, col, geom)
            del reg_keep, rloc; gc.collect()
        plot_tile(tile_loc, key, tile, pk)
        out["levels"][key] = res
        json.dump(out, open(os.path.join(HERE, "out", "submodels.json"), "w"), indent=1, default=float)
        print(key, "done", f"{time.time() - t0:.0f}s", flush=True)
    return out


def _slice_plot(ax, loc, zsel, title, xoff, yoff, unit=1.0):
    f = loc.f
    k = np.argmin(np.abs(loc.z - zsel))
    S = loc.G[:, :, k]
    im = ax.pcolormesh((loc.x - xoff) * unit, (loc.y - yoff) * unit, S.T, shading="gouraud", cmap="inferno")
    ax.set_title(title, fontsize=9, loc="left"); ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, shrink=0.8, label="T (°C)")


def plot_tile(loc, key, tile, pk):
    L = pk.L
    fe = next(l for l in L if l.get("role") == "feol")
    i, j = tile
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _slice_plot(ax, loc, 0.5 * (fe["z0"] + fe["z1"]), f"{key}: tile ({i},{j}) + 50 µm halo, logic FEOL", j * 100.8 - st.DIE_HALF, i * 100.8 - st.DIE_HALF)
    ax.set_xlabel("x in tile (µm)"); ax.set_ylabel("y in tile (µm)")
    ax.add_patch(plt.Rectangle((0, 0), 100.8, 100.8, fill=False, ec="cyan", lw=0.8, ls="--"))
    fig.savefig(os.path.join(HERE, "figs", f"submodel_tile_{key.replace('/', '_')}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_region(loc, key, tile, col, geom):
    L = st.build(key.split("_")[0])
    fe = next(l for l in L if l.get("role") == "feol"); ts = next(l for l in L if l.get("role") == "tsi")
    i, j = tile
    x0, y0 = j * 100.8 - st.DIE_HALF, i * 100.8 - st.DIE_HALF
    fig, axs = plt.subplots(2, 1, figsize=(11, 8))
    _slice_plot(axs[0], loc, fe["z1"] - 0.03, f"{key}: region (columns {col},{col + 1}), device level", x0, y0)
    _slice_plot(axs[1], loc, 0.5 * (ts["z0"] + ts["z1"]), "thinned Si with the nTSVs", x0, y0)
    for ax in axs:
        ax.set_aspect("auto"); ax.set_xlabel("x in tile (µm)"); ax.set_ylabel("y in tile (µm)")
    fig.savefig(os.path.join(HERE, "figs", f"submodel_region_{key.replace('/', '_')}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    # x-z cut
    fig, ax = plt.subplots(figsize=(11, 4))
    iy = np.argmin(np.abs(loc.y - (loc.y[0] + loc.y[-1]) / 2))
    zz = loc.z
    zb = np.array(sorted(set(np.round(zz, 6))))
    zs = np.arange(len(zz))
    im = ax.pcolormesh(loc.x - x0, zs, loc.G[:, iy, :].T, shading="gouraud", cmap="inferno")
    ax.set_ylabel("z node index (µbump → memory BEOL)"); ax.set_xlabel("x in tile (µm)")
    ax.set_title(f"{key}: region x-z cut (z drawn by node index)", fontsize=9, loc="left")
    plt.colorbar(im, ax=ax, label="T (°C)")
    fig.savefig(os.path.join(HERE, "figs", f"submodel_region_xz_{key.replace('/', '_')}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_cell(loc, key, tile):
    L = st.build(key.split("_")[0])
    fe = next(l for l in L if l.get("role") == "feol")
    i, j = tile
    x0, y0 = j * 100.8 - st.DIE_HALF, i * 100.8 - st.DIE_HALF
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    zns = fe["z0"] + 0.090 + 0.023 + 0.045
    _slice_plot(axs[0], loc, zns, f"{key}: 3 x 3 cells, nanosheet level (nm)", loc.x[0], loc.y[0], 1000)
    _slice_plot(axs[1], loc, fe["z0"] + 0.045, "BPR level (nm)", loc.x[0], loc.y[0], 1000)
    fig.savefig(os.path.join(HERE, "figs", f"submodel_cell_{key.replace('/', '_')}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
