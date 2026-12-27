"""demo_lib.py -- everything behind demo.ipynb: pick a GT2N cell, train the PPO for it, design a random die, write its GDS.

Reuses the paper code unchanged (bspdn_paper/paper_lib.py for the package, Green's matrix and the keep-out option set;
bspdn_rl for the environment and the agent; bspdn_tiles for the tile models and the GDS).  The only new setting is the
cell: bspdn_tiles/config.toml [pdk] cell is overridden in memory, so every tile is filled with the chosen cell.

Folder layout: bspdn_demo/ next to bspdn_paper/, bspdn_rl/, bspdn_tiles/, bspdn_coupled/, bspdn_thermal/, bspdn_hier/
and GAA_PDK.zip.  Results go to bspdn_demo/out/ (library cache, policies, GDS).
"""
from __future__ import annotations
import os, sys, json, time, copy, pickle
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "bspdn_paper"), os.path.join(ROOT, "bspdn_rl"), os.path.join(ROOT, "bspdn_coupled"),
           os.path.join(ROOT, "bspdn_thermal"), os.path.join(ROOT, "bspdn_tiles")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import paper_lib as pl                                     # noqa: E402

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
N = 10
_MP = "spawn" if sys.platform == "win32" else "fork"

# Combinational GT2N cells whose width divides the 100.8 um tile together with the 2-row height, so the tile, the die,
# the bumps and the package (and its Green's matrix) stay exactly those of the paper.
CELLS = ["inv_x1", "nand2_x1", "nor2_x1", "aoi21_x1", "buf_x2"]


# =====================================================================================================================
# 1. cells
# =====================================================================================================================
def _cfg(cell):
    import coupled as cp
    from bspdn_tiles import config as bc
    return bc.load_config(os.path.join(cp.TILES, "config.toml"), **{"pdk.cell": cell})


def cell_pdk(cell):
    """PDKData of one cell (LEF shapes, C_int, R_esr, leakage, charge per event), cached by bspdn_tiles."""
    from bspdn_tiles import pdk as bp
    return bp.load_pdk(_cfg(cell), verbose=False)


def cell_table(cells=CELLS):
    """One row per cell: the numbers the PDN model takes from the PDK, and what they mean for a 100.8 um tile."""
    rows = []
    for c in cells:
        cfg = _cfg(c); p = cell_pdk(c)
        f = cfg.activity.clock_ghz * 1e9; a = cfg.activity.alpha_nominal
        tile = 100.8
        sites = int(round(tile / p.cell_w)) * int(round(tile / p.row_h))
        pc = p.p_cell(a, f)
        rows.append(dict(cell=c, width_um=p.cell_w, height_um=p.row_h, c_int_fF=p.c_int * 1e15, r_esr_kohm=p.r_esr / 1e3,
                         i_leak_nA=p.i_leak * 1e9, q_rise_fC=p.q_rise * 1e15, p_cell_nW=pc * 1e9, sites_per_tile=sites,
                         max_W_cm2_at_0p88=0.88 * sites * pc / (tile * 1e-4) ** 2))
    return rows


# =====================================================================================================================
# 2. the 12 design options of one cell, and the RL environment
# =====================================================================================================================
_LIB = {}


def get_lib(cell, verbose=True):
    """bspdn_rl Lib (12 options with the standard keep-out) built with `cell` in every tile.  Cached in out/lib_<cell>.pkl."""
    if cell in _LIB:
        return _LIB[cell]
    path = os.path.join(OUT, f"lib_{cell}.pkl")
    if os.path.exists(path):
        _LIB[cell] = pickle.load(open(path, "rb"))
        return _LIB[cell]
    import library as lb
    from bspdn_tiles import config as bc
    rl = copy.deepcopy(lb.load_rl_config())
    rl["knobs"]["keepout"] = [pl.SCHEMES["K"]]
    orig = bc.load_config
    def load_config(path, **kw):                       # every config the library builds gets the chosen cell
        kw.setdefault("pdk.cell", cell)
        return orig(path, **kw)
    t0 = time.time()
    bc.load_config = load_config
    try:
        L = lb.Lib(rl=rl, cache=False, verbose=False)
    finally:
        bc.load_config = orig
    pickle.dump(L, open(path, "wb"))
    _LIB[cell] = L
    if verbose:
        print(f"{cell}: {L.k} design options in {time.time() - t0:.0f} s")
    return L


def get_env(cell):
    import env as en
    e = en.BSPDNEnv(get_lib(cell, verbose=False), pl.PACKAGE, G=pl.green())
    _obs = e.obs
    e.obs = lambda: np.delete(_obs(), pl.KO_COL, axis=1)      # 32 features, as in the paper
    return e


def option_table(cell):
    L = get_lib(cell); c = L.option_cost()
    return [dict(option=o.idx, pitch_um=o.pitch, slit_nm=o.slit_nm, bsm_um=o.bsm_w, ntsv=int(o.ntsv), cells=o.cells,
                 lost_pct=100 * o.lost_frac, cost=float(c[o.idx])) for o in L.opts]


# =====================================================================================================================
# 3. PPO training (same agent and settings as the paper, rl_config.toml [train])
# =====================================================================================================================
_W = {}


def _winit(cell):
    _W["env"] = get_env(cell); _W["agent"] = None


def _episode(args):
    import agent as ag
    params, seed = args
    env = _W["env"]
    if _W["agent"] is None:
        _W["agent"] = ag.Agent(params["mu"].size, params["k"])
    agent = _W["agent"]; agent.set_params(params)
    rng = np.random.default_rng(seed)
    o = env.reset(rng=rng); M = env.mask.reshape(-1, env.k)
    traj = dict(obs=[], act=[], logp=[], rew=[], mask=M)
    done = False
    while not done:
        a, lp = agent.act(o, M, rng)
        o2, r, done, m = env.step(a)
        traj["obs"].append(o); traj["act"].append(a); traj["logp"].append(lp); traj["rew"].append(r.ravel())
        o = o2
    return traj, dict(cost=m["cost"], worst_mV=m["worst_mV"], design=m["design_cost"])


def policy_path(cell):
    return os.path.join(OUT, f"policy_{cell}.npz")


def train(cell, updates=None, episodes=None, workers=3, seed=0, progress=None):
    """Train the PPO for `cell`.  Returns the log (one row per update).  progress(row) is called after every update."""
    import agent as ag
    env = get_env(cell)
    T = dict(env.rl["train"])
    updates = updates or T["updates"]; episodes = episodes or T["episodes_per_update"]
    o = env.reset(rng=np.random.default_rng(0))
    agent = ag.Agent(o.shape[1], env.k, lr=T["lr"], seed=seed)
    rng = np.random.default_rng(seed)
    X = []
    for _ in range(6):                                   # observation normalisation from random designs
        o = env.reset(rng=rng); X.append(o)
        for _ in range(env.T_steps):
            a = np.array([rng.choice(np.flatnonzero(m)) for m in env.mask.reshape(-1, env.k)])
            o, *_ = env.step(a); X.append(o)
    agent.update_norm(np.concatenate(X))
    pool = mp.get_context(_MP).Pool(workers, initializer=_winit, initargs=(cell,)) if workers > 1 else None
    if pool is None:
        _W["env"] = env; _W["agent"] = None
    log, t0 = [], time.time()
    for it in range(updates):
        params = agent.get_params()
        jobs = [(params, int(seed * 100000 + it * 1000 + e)) for e in range(episodes)]
        res = pool.map(_episode, jobs) if pool else list(map(_episode, jobs))
        O, A, LP, MK, RET = [], [], [], [], []
        for traj, _ in res:
            G = np.zeros_like(traj["rew"][0]); rets = []
            for r in reversed(traj["rew"]):
                G = r / 10.0 + T["gamma"] * G; rets.append(G)
            rets.reverse()
            for s in range(len(traj["obs"])):
                O.append(traj["obs"][s]); A.append(traj["act"][s]); LP.append(traj["logp"][s]); MK.append(traj["mask"])
                RET.append(rets[s])
        O, A, LP, MK, RET = map(np.concatenate, (O, A, LP, MK, RET))
        agent.ppo_update(O, A, LP, MK, RET, clip=T["clip"], epochs=T["epochs"], ent=T["entropy"], rng=rng)
        row = dict(update=it, time_s=time.time() - t0, cost=float(np.mean([i["cost"] for _, i in res])),
                   worst_mV=float(np.mean([i["worst_mV"] for _, i in res])), design=float(np.mean([i["design"] for _, i in res])))
        log.append(row)
        if progress:
            progress(row)
    if pool:
        pool.close()
    p = agent.get_params()
    np.savez(policy_path(cell), mu=p["mu"], sd=p["sd"], k=p["k"], **{f"pi{i}": w for i, w in enumerate(p["pi"])},
             **{f"v{i}": w for i, w in enumerate(p["v"])})
    json.dump(log, open(os.path.join(OUT, f"train_{cell}.json"), "w"))
    return log


def load_agent(cell):
    import agent as ag
    d = np.load(policy_path(cell))
    a = ag.Agent(d["mu"].size, int(d["k"]))
    a.set_params(dict(pi=[d[f"pi{i}"] for i in range(6)], v=[d[f"v{i}"] for i in range(6)], mu=d["mu"], sd=d["sd"]))
    return a


def train_log(cell):
    p = os.path.join(OUT, f"train_{cell}.json")
    return json.load(open(p)) if os.path.exists(p) else []


# =====================================================================================================================
# 4. a random die, the PPO design, the GDS
# =====================================================================================================================
def random_power_map(cell, seed=None):
    """W per tile, from the training distribution (rl_config.toml [maps])."""
    import env as en
    return en.random_map(get_lib(cell, verbose=False), np.random.default_rng(seed))


def design(cell, P):
    """Greedy PPO episode on power map P.  Returns one dict per step (0 = cheapest-fit start)."""
    env = get_env(cell); agent = load_agent(cell)
    o = env.reset(P=P); M = env.mask.reshape(-1, env.k)
    m = env.m
    steps = [dict(step=0, A=m["A"].copy(), drop=m["drop"].copy(), dT=m["dT"].copy(), design=m["design_cost"],
                  ntsv=m["ntsv"], util=m["util"].copy())]
    done = False
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a)
        steps.append(dict(step=env.t, A=m["A"].copy(), drop=m["drop"].copy(), dT=m["dT"].copy(), design=m["design_cost"],
                          ntsv=m["ntsv"], util=m["util"].copy()))
    return steps


def write_gds(cell, A, path=None, pdk_cells=False):
    """GDS of the whole 10 x 10 die: one GDS cell per option used, placed as references.  pdk_cells=True places the
    real GT2N cell layout (from the PDK GDS) instead of the abstract cell (bspdn_tiles config pdk.use_pdk_gds)."""
    import gdstk
    from bspdn_tiles import layout as ly
    L = get_lib(cell, verbose=False)
    cfgs = L.cfgs
    if pdk_cells:
        cfgs = [copy.deepcopy(c) for c in cfgs]
        for c in cfgs:
            c.pdk.use_pdk_gds = True
    path = path or os.path.join(OUT, f"die_{cell}.gds")
    glib = ly._new_library(cfgs[0])
    cdef = ly._cell_def(glib, L.pdk, gdstk, cfgs[0])
    tc = {a: ly.tile_cell(glib, L.geoms[a], L.pdk, cfgs[a], cell=cdef) for a in sorted(set(np.asarray(A).ravel().tolist()))}
    top = glib.new_cell(f"BSPDN_DIE_{cell.upper()}")
    for i in range(N):
        for j in range(N):
            top.add(gdstk.Reference(tc[int(A[i, j])], (j * L.der.tile_um, i * L.der.tile_um)))
    glib.write_gds(path)
    return path


# =====================================================================================================================
# 5. pictures read back from the GDS
# =====================================================================================================================
PDK_LAYERS = {"ACT": (2, 0), "GATE": (3, 0), "SDCON": (10, 0), "BPR": (8, 0), "VBPR": (9, 0), "M0": (20, 0), "M1": (25, 0)}


def pdk_cell_polys(cell):
    """Polygons of the real GT2N cell layout (PDK GDS), per layer name.  Returns (polys, bbox, full cell name)."""
    import gdstk
    from bspdn_tiles import layout as ly
    gds, _ = ly.pdk_gds_files(_cfg(cell))
    key = ("pdk_gds", gds)
    if key not in _W:
        _W[key] = gdstk.read_gds(gds)
    lib = _W[key]
    c = next(c for c in lib.cells if c.name.lower().endswith(f"_{cell}_" + _cfg(cell).pdk.flavor.lower()))
    out = {}
    for nm, (ly_, dt) in PDK_LAYERS.items():
        out[nm] = [p.points for p in c.get_polygons() if p.layer == ly_ and p.datatype == dt]
    return out, c.bounding_box(), c.name


def gds_layers(cell, pdk_cells=True):
    """(layer, datatype) of every BSPDN layer in the GDS written by write_gds (abstract or PDK-aligned map)."""
    from bspdn_tiles import layout as ly
    cfg = copy.deepcopy(get_lib(cell, verbose=False).cfgs[0])
    cfg.pdk.use_pdk_gds = bool(pdk_cells)
    return ly.layer_map(cfg, ly.pdk_gds_files(cfg)[1] if pdk_cells else None)


def read_die(path):
    """Read a die GDS back: {(i, j): (tile cell, origin)} and the tile size."""
    import gdstk
    lib = gdstk.read_gds(path)
    top = next(c for c in lib.cells if c.name.startswith("BSPDN_DIE"))
    T = 100.8
    return {(int(round(r.origin[1] / T)), int(round(r.origin[0] / T))): (r.cell, tuple(r.origin)) for r in top.references}, T


def polys(cell, lt, origin=(0, 0), window=None, depth=None):
    """Polygons of one (layer, datatype) in a GDS cell (references flattened), shifted by origin, optionally clipped
    to a window (x0, y0, x1, y1) by bounding box."""
    out = []
    for p in cell.get_polygons(layer=lt[0], datatype=lt[1], depth=depth):
        q = p.points + np.asarray(origin)
        if window is not None:
            (a, b), (c, d) = q.min(0), q.max(0)
            if c < window[0] or a > window[2] or d < window[1] or b > window[3]:
                continue
        out.append(q)
    return out


def zoom(tile, window, lmap):
    """Shapes of one tile cell inside window (x0, y0, x1, y1), without flattening the ~5e5 placed cells:
    returns {key: [polygons]} for the tile's own layers, the slits (liner, slit, keep-out) and the std cells (by layer)."""
    x0, y0, x1, y1 = window
    def inwin(q):
        (a, b), (c, d) = q.min(0), q.max(0)
        return not (c < x0 or a > x1 or d < y0 or b > y1)
    out = {}
    for key in ("BPR_VDD", "BPR_VSS", "BSM_VDD", "BSM_VSS", "GRIDX_VDD", "GRIDX_VSS", "GRIDY_VDD", "GRIDY_VSS"):
        lt = lmap[key]
        out[key] = [p.points for p in tile.polygons if p.layer == lt[0] and p.datatype == lt[1] and inwin(p.points)]
    inv = {v: k for k, v in lmap.items()}
    for r in tile.references:
        c = r.cell
        if c.name.startswith("NTSV_"):
            if not (x0 - 1 <= r.origin[0] <= x1 + 1 and y0 - 1 <= r.origin[1] <= y1 + 1):
                continue
            for p in c.polygons:
                k = inv.get((p.layer, p.datatype))
                q = p.points + np.asarray(r.origin)
                if k and inwin(q):
                    out.setdefault(k, []).append(q)
        else:                                            # a row of standard cells: one array reference
            ox, oy = r.origin
            rep = r.repetition
            ncol = int(rep.columns) if rep is not None and rep.columns else 1
            sx = float(rep.spacing[0]) if rep is not None and rep.spacing is not None else 0.0
            if oy < y0 - 0.3 or oy > y1 + 0.3:
                continue
            k0 = max(0, int(np.floor((x0 - ox) / sx)) - 1) if sx else 0
            k1 = min(ncol, int(np.ceil((x1 - ox) / sx)) + 1) if sx else 1
            for p in c.get_polygons():
                lt = (p.layer, p.datatype)
                pts = p.points.copy()
                if r.x_reflection:
                    pts[:, 1] = -pts[:, 1]
                for k in range(k0, k1):
                    q = pts + np.array([ox + k * sx, oy])
                    if inwin(q):
                        out.setdefault(("cell", lt), []).append(q)
    return out
