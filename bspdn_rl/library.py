"""library.py -- the design options of one tile (the RL action) and one merged electrical context for all of them.

An option = nTSV pitch x slit length x keep-out mode x BSM strap width (config: rl_config.toml [knobs]).  Each option is
a bspdn_tiles template built with its own config (keep-out and BSM width are config keys there), with its reduced tile
model characterised by bspdn_tiles.tilenet (exact at DC).  The domain solve only reads the tile models, the global grid
and the package, so tiles with different options join in one domain exactly as before.

Lib(...) has the attributes of bspdn_coupled.Ctx (cfg, pdk, der, tmpls, names, geoms, models, P, ev, full_network), so
bspdn_coupled.electrical / electrothermal / FEM work on it unchanged.
"""
from __future__ import annotations
import os, sys, time, pickle, itertools, dataclasses, tomllib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bspdn_coupled"))
import coupled as cp                                            # noqa: E402  (also puts bspdn_tiles / bspdn_thermal on the path)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm
from bspdn_tiles import evaluate as be
import power as pw

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def load_rl_config(path=None):
    with open(path or os.path.join(HERE, "rl_config.toml"), "rb") as f:
        return tomllib.load(f)


@dataclasses.dataclass
class Option:
    idx: int
    name: str
    pitch: float
    slit_nm: float
    keepout: str          # "rect" | "none"
    bsm_w: float
    ntsv: float           # per tile
    sites: int
    cells: int            # sites left after keep-out
    lost_frac: float
    size_w: float         # slit-size cost weight
    r_tsv: float


class Lib:
    def __init__(self, rl=None, verbose=True, cache=None):
        self.rl = rl or load_rl_config()
        K = self.rl["knobs"]
        cache = self.rl["train"].get("cache_library", False) if cache is None else cache
        t0 = time.time()
        key = "lib_" + "_".join(f"{v}" for v in (K["pitches_um"], K["slit_lengths_nm"], K["keepout"], K["bsm_width_um"]))
        key = key.replace(" ", "").replace("[", "").replace("]", "").replace(",", "-").replace("'", "")
        cpath = os.path.join(OUT, key + ".pkl")
        base = bc.load_config(os.path.join(cp.TILES, "config.toml"))
        self.pdk = bp.load_pdk(base, verbose=False)
        if cache and os.path.exists(cpath):
            with open(cpath, "rb") as f:
                d = pickle.load(f)
            self.cfgs, self.der, self.tmpls, self.geoms, self.models = d["cfgs"], d["der"], d["tmpls"], d["geoms"], d["models"]
        else:
            self.cfgs, self.tmpls, self.geoms, self.models = [], [], [], []
            for ko, bw in itertools.product(K["keepout"], K["bsm_width_um"]):
                cfg = bc.load_config(os.path.join(cp.TILES, "config.toml"), **{
                    "ntsv.pitches_um": list(K["pitches_um"]), "ntsv.slit_lengths_nm": list(K["slit_lengths_nm"]),
                    "ntsv.koz": ko, "bsm.width_um": bw})
                der = bc.check_grid(cfg, self.pdk.row_h, self.pdk.cpp, self.pdk.cell_w)
                for t in bt.make_templates(cfg, self.pdk, der):
                    nm = f"{t.name}_{'K' if ko == 'rect' else 'S'}{'' if bw == min(K['bsm_width_um']) else 'W'}"
                    t = dataclasses.replace(t, idx=len(self.tmpls), name=nm)
                    g = bg.build_geometry(der, t, cfg)
                    self.cfgs.append(cfg); self.tmpls.append(t); self.geoms.append(g)
                    self.models.append(tn.characterize(g, cfg, self.pdk))
            self.der = der
            if cache:
                with open(cpath, "wb") as f:
                    pickle.dump(dict(cfgs=self.cfgs, der=self.der, tmpls=self.tmpls, geoms=self.geoms, models=self.models), f)
        self.cfg = self.cfgs[0]
        self.names = [t.name for t in self.tmpls]
        self.opts = []
        n_sparse = None
        for t, g, m, c in zip(self.tmpls, self.geoms, self.models, self.cfgs):
            e = m.extract
            self.opts.append(Option(t.idx, t.name, t.pitch, t.length * 1e3, c.ntsv.koz, c.bsm.width_um, float(e["ntsv"]),
                                    int(e["sites"]), int(e["cells"]), 1 - e["cells"] / e["sites"], t.cost_weight, t.r_tsv))
        self.k = len(self.opts)
        self.ntsv = np.array([o.ntsv for o in self.opts])
        self.cells = np.array([o.cells for o in self.opts], float)
        self.P = pm.load_power_map(self.cfg, self.der)                   # the project's power map (W per tile)
        self.ev = be.Evaluator(self.cfg, self.pdk, self.der, self.tmpls, self.models, self.P)
        self.p_cell = self.pdk.p_cell(self.cfg.activity.alpha_nominal, self.cfg.activity.clock_ghz * 1e9)
        self.tile_cm2 = (self.der.tile_um * 1e-4) ** 2
        self._full = {}
        if verbose:
            print(f"{self.k} design options ready in {time.time() - t0:.0f} s (tile {self.der.tile_um} um)")

    # --- the Ctx interface used by bspdn_coupled -----------------------------------------------------------------
    def full_network(self, a):
        if a not in self._full:
            self._full[a] = pw.full_network(self.geoms[a], self.cfgs[a], self.pdk)
        return self._full[a]

    def index(self, name):
        return self.names.index(name)

    def option_cost(self, a=None):
        """Design (pull) cost of every option, tile units (rl_config [cost])."""
        C = self.rl["cost"]
        n0 = self.ntsv.min()
        c = np.array([C["w_ntsv"] * o.ntsv / n0 * o.size_w + C["w_cells_lost"] * o.lost_frac
                      + C["w_slit_first"] * (o.keepout == "none")
                      + C["w_bsm_wide"] * (o.bsm_w > min(p.bsm_w for p in self.opts)) for o in self.opts])
        return c if a is None else c[a]

    def table(self):
        c = self.option_cost()
        rows = [f"{'#':>2} {'option':22s} {'pitch':>6} {'slit':>5} {'KOZ':>5} {'BSM':>6} {'nTSV':>7} {'cells':>7} {'lost%':>6} {'cost':>6}"]
        for o in self.opts:
            rows.append(f"{o.idx:2d} {o.name:22s} {o.pitch:6.2f} {o.slit_nm:5.0f} {o.keepout:>5} {o.bsm_w:6.3f} {o.ntsv:7.0f} "
                        f"{o.cells:7d} {100 * o.lost_frac:6.1f} {c[o.idx]:6.2f}")
        return "\n".join(rows)


if __name__ == "__main__":
    L = Lib()
    print(L.table())
    print("peak tile", L.P.max() * 1e3, "mW =", L.P.max() / L.tile_cm2, "W/cm2; total", L.P.sum() * 1e3, "mW")
