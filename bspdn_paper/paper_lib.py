"""paper_lib.py -- every computation behind the data figures of the paper (the figures marked "(codes)" in figures.pptx).

The notebook paper_figures.ipynb calls these functions and plots the results.  Every function saves its result in
out/ and loads it again on the next call, so the plots can be redrawn without recomputing (pass redo=True to recompute).

Folder layout: bspdn_paper/ next to bspdn_rl/, bspdn_tiles/, bspdn_coupled/, bspdn_thermal/ and GAA_PDK.zip.
The RL code, the tile models and the thermal models are used unchanged.  Two settings are made here:
  * PACKAGE = "lidless" (board h = 10 W/m2K) for every figure.
  * The lidless TIM is k = 3.5 W/mK (same material as the lidded TIM1), as in the reported lidless run
    (reports/lidless_tim_k35_run).  bspdn_thermal/stack.py still says k = 1; patch_tim() changes it in memory only.
    The RL Green's matrix for this package is built here (out/green_lidless_tim3.5_h10.npz), the one in bspdn_rl/out
    (k = 1) is not touched.
"""
from __future__ import annotations
import os, sys, json, time, copy, pickle, dataclasses, itertools
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "bspdn_rl"), os.path.join(ROOT, "bspdn_coupled"), os.path.join(ROOT, "bspdn_thermal"),
           os.path.join(ROOT, "bspdn_tiles")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

PACKAGE = "lidless"
BOARD = "h10"
TIM_K = {"lidless": 3.5}          # W/mK; None or a missing key = keep stack.py
N = 10
_MP = "spawn" if sys.platform == "win32" else "fork"     # Windows has no fork
# Every die in the paper uses the standard keep-out (50 nm KOZ around every slit).  A tile picks 1 of 12 options
# (nTSV pitch x slit length x BSM width).  scheme="K" (default) builds those 12; scheme=None would build the full
# bspdn_rl library (24, including the slit-first process), which the paper does not use.
SCHEMES = {"K": "rect", "S": "none"}
KO_COL = 18        # observation column of the keep-out flag (constant for one scheme): dropped, 33 -> 32 features


# =====================================================================================================================
# 0. set-up: TIM patch, Green's matrix, library
# =====================================================================================================================
def patch_tim(k=None):
    """stack.build() returns the lidless TIM with conductivity k (both directions).  Idempotent."""
    import stack as st
    k = TIM_K.get("lidless") if k is None else k
    if k is None:
        return
    if not hasattr(st, "_build_orig"):
        st._build_orig = st.build
    def build(variant="lidded", *a, **kw):
        L = st._build_orig(variant, *a, **kw)
        if variant == "lidless":
            for l in L:
                if l["name"] == "TIM":
                    l["kz"] = l["kxy"] = float(k)
                    l["src"] = f"50 um, k {k} (paper setting, bspdn_paper/paper_lib.py)"
        return L
    st.build = build


def _tag(package=PACKAGE):
    k = TIM_K.get(package)
    return f"{package}" + (f"_tim{k:g}" if k is not None else "")


def green(package=PACKAGE, board=BOARD, redo=False, verbose=True):
    """FEM Green's matrix (100 x 100, K/W) of the package, same method as bspdn_rl/thermal_green.py."""
    path = os.path.join(OUT, f"green_{_tag(package)}_{board}.npz")
    if os.path.exists(path) and not redo:
        return np.load(path)["G"]
    patch_tim()
    import thermal_green as tg, coupled as cp
    t0 = time.time()
    pk = cp.fem(package, board)
    G = np.full((N * N, N * N), np.nan)
    z = np.zeros((N, N))
    for (i, j) in [(i, j) for i in range(N // 2) for j in range(i, N // 2)]:
        src = {r: z.copy() for r in cp.ROLES}; src["feol"][i, j] = 1.0
        T = pk.solve(src, tol=1e-9)["Tl"]["feol"] - cp.st.T_AMB
        for op, (a, b) in enumerate(tg._d4(i, j)):
            G[:, a * N + b] = tg._apply(T, op).ravel()
        if verbose:
            print(f"  green {package}: tile ({i},{j}) done, {time.time() - t0:.0f} s", flush=True)
    np.savez(path, G=G)
    return G


_LIB = {}


def get_lib(scheme="K"):
    """RL design options (bspdn_rl/library.py), cached in bspdn_rl/out/lib_*.pkl after the first build.
    scheme "K" (paper): the 12 options with the standard keep-out; None: the full bspdn_rl library."""
    if scheme not in _LIB:
        import library as lb
        rl = copy.deepcopy(lb.load_rl_config())
        if scheme is not None:
            rl["knobs"]["keepout"] = [SCHEMES[scheme]]
        _LIB[scheme] = lb.Lib(rl=rl, cache=True, verbose=False)
    return _LIB[scheme]


def get_env(package=PACKAGE, steps=None, scheme="K"):
    import env as en
    lib = get_lib(scheme)
    e = en.BSPDNEnv(lib, package, G=green(package))
    if scheme is not None:                       # one scheme: the keep-out flag of the design features is constant
        _obs = e.obs
        e.obs = lambda: np.delete(_obs(), KO_COL, axis=1)
    if steps:
        e.T_steps = steps
    return e


# =====================================================================================================================
# 1. the IR drop of one design, the same way for every figure
# =====================================================================================================================
def die_ir(env, P, A, dynamic=True, settle=3):
    """Static and dynamic IR drop (mV, per tile) of design A on power map P (W per tile) at the operating temperature.

    Static : the RL environment's fast model (domain static solve, exact at DC) with the temperature feedback converged
             (leakage(T) on the power, R(T) on the drop), i.e. exactly what the reward sees.
    Dynamic: bspdn_tiles Domain.dynamic (load step + clock ripple, quasi-static tiles) at the same hot power P_hot, and
             the same R(T) factor per tile.  No decap cells and no package C, so it is conservative.
    """
    from bspdn_tiles.domain import Domain
    env.reset(P=P, A0=A)
    for _ in range(settle):
        m = env._evaluate(np.asarray(A, int))
    out = dict(static=m["drop"].copy(), dT=m["dT"].copy(), T=m["T"].copy(), cost=m["cost"], design_cost=m["design_cost"],
               ntsv=m["ntsv"], fit_ok=m["fit_ok"])
    if dynamic:
        lib = env.lib
        D = Domain(lib.cfg, lib.der, lib.models, np.asarray(A, int), m["P_hot"])
        r = D.dynamic(lib.pdk, D.static())
        out["dynamic"] = r.dyn_worst * (1 + env.rl["physics"]["beta_per_K"] * (m["T"] - en_T_AMB()))
    return out


def en_T_AMB():
    import env as en
    return en.T_AMB


def unseen_maps(n=100, base=900000):
    """Power maps never used in training (training seeds are < 200000 for seed 0; see repeatability for the others)."""
    import env as en
    lib = get_lib()
    return [en.random_map(lib, np.random.default_rng(base + i)) for i in range(n)]


# =====================================================================================================================
# 2. PPO training with a log of every environment step (Fig. 8) and checkpoints
# =====================================================================================================================
_W = {}


def _winit(package, scheme="K"):
    _W["env"] = get_env(package, scheme=scheme)
    _W["agent"] = None


def _episode(args):
    import agent as ag
    params, seed, greedy = args
    env = _W["env"]
    if _W["agent"] is None:
        _W["agent"] = ag.Agent(params["mu"].size, params["k"])
    agent = _W["agent"]; agent.set_params(params)
    rng = np.random.default_rng(seed)
    o = env.reset(rng=rng)
    M = env.mask.reshape(-1, env.k)
    traj = dict(obs=[], act=[], logp=[], rew=[], mask=M)
    steps = []
    done = False
    while not done:
        a, lp = agent.act(o, M, rng, greedy=greedy)
        o2, r, done, m = env.step(a)
        traj["obs"].append(o); traj["act"].append(a); traj["logp"].append(lp); traj["rew"].append(r.ravel())
        # die reward of this step (sum of the tile rewards) and the whole-die worst IR drop after the step
        steps.append(dict(reward=float(r.sum()), worst_mV=float(m["worst_mV"]), dT_max=float(m["dT_max"]),
                          design=float(m["design_cost"]), ntsv=float(m["ntsv"])))
        o = o2
    return traj, dict(steps=steps, cost=m["cost"], worst_mV=m["worst_mV"], ir_ok=m["ir_ok"], seed=seed)


def save_agent(agent, name):
    p = agent.get_params()
    np.savez(os.path.join(OUT, f"policy_{name}.npz"), mu=p["mu"], sd=p["sd"], k=p["k"],
             **{f"pi{i}": w for i, w in enumerate(p["pi"])}, **{f"v{i}": w for i, w in enumerate(p["v"])})


def load_agent(name):
    import agent as ag
    d = np.load(os.path.join(OUT, f"policy_{name}.npz"))
    a = ag.Agent(d["mu"].size, int(d["k"]))
    a.set_params(dict(pi=[d[f"pi{i}"] for i in range(6)], v=[d[f"v{i}"] for i in range(6)], mu=d["mu"], sd=d["sd"]))
    return a


def train(name="main", seed=None, updates=None, episodes=None, workers=None, ckpt_at=(), package=PACKAGE, redo=False,
          verbose=True, scheme="K"):
    """Same PPO as bspdn_rl/train.py (same agent, settings from rl_config.toml [train]), plus a per-step log.
    Returns (agent, log); log["steps"] = one row per environment step in training order."""
    import agent as ag
    path = os.path.join(OUT, f"train_{name}.json")
    if os.path.exists(path) and os.path.exists(os.path.join(OUT, f"policy_{name}.npz")) and not redo:
        return load_agent(name), json.load(open(path))
    env = get_env(package, scheme=scheme)
    T = dict(env.rl["train"])
    seed = T["seed"] if seed is None else seed
    updates = T["updates"] if updates is None else updates
    episodes = T["episodes_per_update"] if episodes is None else episodes
    workers = T["workers"] if workers is None else workers
    lib = env.lib
    o = env.reset(rng=np.random.default_rng(0))
    agent = ag.Agent(o.shape[1], lib.k, lr=T["lr"], seed=seed)
    rng = np.random.default_rng(seed)
    X = []
    for e in range(6):
        o = env.reset(rng=rng); X.append(o)
        for _ in range(env.T_steps):
            a = np.array([rng.choice(np.flatnonzero(m)) for m in env.mask.reshape(-1, lib.k)])
            o, *_ = env.step(a); X.append(o)
    agent.update_norm(np.concatenate(X))
    pool = None
    if workers > 1:
        pool = mp.get_context(_MP).Pool(workers, initializer=_winit, initargs=(package, scheme))
    else:
        _W["env"] = env; _W["agent"] = None
    log = dict(name=name, seed=seed, package=package, scheme=scheme, updates=updates, episodes_per_update=episodes,
               steps_per_episode=env.T_steps, steps=[], updates_log=[], checkpoints=[])
    t0 = time.time(); scale = 10.0
    if 0 in ckpt_at:
        save_agent(agent, f"{name}_ep0"); log["checkpoints"].append(0)
    for it in range(updates):
        params = agent.get_params()
        jobs = [(params, int(seed * 100000 + it * 1000 + e), False) for e in range(episodes)]
        res = pool.map(_episode, jobs) if pool else list(map(_episode, jobs))
        O, A, LP, MK, RET = [], [], [], [], []
        for e_i, (traj, info) in enumerate(res):
            G = np.zeros_like(traj["rew"][0]); rets = []
            for r in reversed(traj["rew"]):
                G = r / scale + T["gamma"] * G; rets.append(G)
            rets.reverse()
            for s in range(len(traj["obs"])):
                O.append(traj["obs"][s]); A.append(traj["act"][s]); LP.append(traj["logp"][s]); MK.append(traj["mask"])
                RET.append(rets[s])
            for s, row in enumerate(info["steps"]):
                log["steps"].append(dict(row, update=it, episode=it * episodes + e_i, step_in_ep=s + 1))
        O, A, LP, MK, RET = map(np.concatenate, (O, A, LP, MK, RET))
        st_ = agent.ppo_update(O, A, LP, MK, RET, clip=T["clip"], epochs=T["epochs"], ent=T["entropy"], rng=rng)
        inf = [i for _, i in res]
        log["updates_log"].append(dict(update=it, time_s=time.time() - t0, cost=float(np.mean([i["cost"] for i in inf])),
                                       worst_mV=float(np.mean([i["worst_mV"] for i in inf])), entropy=float(st_[2])))
        ep_done = (it + 1) * episodes
        if ep_done in ckpt_at:
            save_agent(agent, f"{name}_ep{ep_done}"); log["checkpoints"].append(ep_done)
        if verbose and (it % 20 == 0 or it == updates - 1):
            u = log["updates_log"][-1]
            print(f"[{name}] update {it:4d}  {u['time_s']:6.0f} s  cost {u['cost']:7.1f}  worst {u['worst_mV']:5.1f} mV", flush=True)
    if pool:
        pool.close()
    save_agent(agent, name)
    json.dump(log, open(path, "w"))
    return agent, log


def policy_design(env, agent, P):
    o = env.reset(P=P)
    M = env.mask.reshape(-1, env.k)
    done, hist = False, [dict(step=0, worst_mV=env.m["worst_mV"], cost=env.m["cost"])]
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a)
        hist.append(dict(step=env.t, worst_mV=m["worst_mV"], cost=m["cost"], reward=float(r.sum())))
    return m["A"].copy(), hist


# =====================================================================================================================
# 3. Fig. 8c: IR drop step by step inside one episode, for checkpoints of the training
# =====================================================================================================================
def checkpoint_episodes(name="main", seeds=(900101,), steps=None, redo=False, scheme="K"):
    """For every saved checkpoint of training `name`: the greedy policy on unseen dies, worst IR after every step.
    steps: run the episode longer than in training (None = as trained)."""
    path = os.path.join(OUT, f"ckpt_episodes_{name}.json")
    if os.path.exists(path) and not redo:
        return json.load(open(path))
    log = json.load(open(os.path.join(OUT, f"train_{name}.json")))
    env = get_env(steps=steps, scheme=scheme)
    out = []
    for ep in log["checkpoints"] + [log["updates"] * log["episodes_per_update"]]:
        nm = f"{name}_ep{ep}" if os.path.exists(os.path.join(OUT, f"policy_{name}_ep{ep}.npz")) else name
        ag_ = load_agent(nm)
        for s in seeds:
            P = __import__("env").random_map(env.lib, np.random.default_rng(s))
            A, hist = policy_design(env, ag_, P)
            out.append(dict(episodes=ep, seed=s, hist=hist))
    out = [dict(o, hist=[{k: float(v) for k, v in h.items()} for h in o["hist"]]) for o in out]
    json.dump(out, open(path, "w"))
    return out


# =====================================================================================================================
# 4. Fig. 9: static and dynamic IR drop of the PPO design on 100 unseen dies
# =====================================================================================================================
def _eval_die(args):
    name, base, i, dynamic, scheme = (tuple(args) + ("K",))[:5]
    env = _W.get(("env_eval", scheme)) or _W.setdefault(("env_eval", scheme), get_env(scheme=scheme))
    agent = _W.get(("agent", name)) or _W.setdefault(("agent", name), load_agent(name))
    import env as en
    P = en.random_map(env.lib, np.random.default_rng(base + i))
    import search as se
    env.reset(P=P)
    A0 = se.cheapest_fit(env)
    A, _ = policy_design(env, agent, P)
    row = dict(seed=base + i, peak_W_cm2=float(P.max() / env.lib.tile_cm2))
    for key, AA in (("PPO", A), ("cheapest", A0)):
        r = die_ir(env, P, AA, dynamic=dynamic)
        row[key] = dict(static_max=float(r["static"].max()), static_mean=float(r["static"].mean()),
                        dT_max=float(r["dT"].max()), ntsv=r["ntsv"], design_cost=r["design_cost"], fit_ok=bool(r["fit_ok"]))
        if dynamic:
            row[key].update(dynamic_max=float(r["dynamic"].max()), dynamic_mean=float(r["dynamic"].mean()))
    return row


def unseen_benchmark(name="main", n=100, base=900000, workers=3, dynamic=True, redo=False, tag=None, verbose=True,
                     scheme="K"):
    """PPO design (and the cheapest-fit start design, for reference) on n unseen dies: worst / mean static and dynamic IR."""
    path = os.path.join(OUT, f"unseen_{tag or name}_{n}.json")
    if os.path.exists(path) and not redo:
        return json.load(open(path))
    jobs = [(name, base, i, dynamic, scheme) for i in range(n)]
    t0 = time.time()
    if workers > 1:
        with mp.get_context(_MP).Pool(workers) as pool:
            rows = pool.map(_eval_die, jobs, chunksize=1)
    else:
        rows = [_eval_die(j) for j in jobs]
    if verbose:
        print(f"{n} dies in {time.time() - t0:.0f} s", flush=True)
    json.dump(rows, open(path, "w"))
    return rows


# =====================================================================================================================
# 5. Fig. 10: retrain the PPO many times (new seed each time), each run on its own 100 unseen dies
# =====================================================================================================================
REP_DIR = os.path.join(OUT, "repeat")            # old 24-option runs; the paper's runs go to out/repeat_K


def rep_dir(scheme="K"):
    return REP_DIR if scheme is None else f"{REP_DIR}_{scheme}"


def _rep_one(args):
    r, updates, n_dies, dynamic, scheme = (tuple(args) + ("K",))[:5]
    d = rep_dir(scheme)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"run_{r:03d}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    name = f"rep{scheme or ''}{r:03d}"
    train(name=name, seed=r, updates=updates, workers=1, verbose=False, scheme=scheme)
    # unseen dies of this run: seeds 10^7 + 1000 r + i (training seeds of run r are r * 1e5 + it * 1e3 + e < 10^7)
    rows = [_eval_die((name, 10_000_000 + 1000 * r, i, dynamic, scheme)) for i in range(n_dies)]
    _W.pop(("agent", name), None)
    out = dict(run=r, seed=r, scheme=scheme, time_s=time.time() - t0, dies=rows,
               static_max_mean=float(np.mean([d_["PPO"]["static_max"] for d_ in rows])),
               dynamic_max_mean=float(np.mean([d_["PPO"]["dynamic_max"] for d_ in rows])) if dynamic else None)
    json.dump(out, open(path, "w"))
    for f in (f"policy_{name}.npz", f"train_{name}.json"):          # keep only the result
        try:
            os.remove(os.path.join(OUT, f))
        except OSError:
            pass
    print(f"[{scheme}] run {r}: {out['time_s'] / 60:.1f} min, mean worst static {out['static_max_mean']:.2f} mV", flush=True)
    return out


def repeatability(n_runs=50, first=1, updates=None, n_dies=100, parallel=3, dynamic=True, scheme="K"):
    """Retrain the PPO n_runs times (seed = run number), each run on its own 100 unseen dies.
    Runs already in out/repeat_<scheme>/ are kept (the job can be stopped and started again).  Each run: ~5-8 min
    training on one core + ~4 min dynamic IR of 100 dies.  parallel = runs at once (each needs ~1.5 GB)."""
    d = rep_dir(scheme)
    runs = list(range(first, first + n_runs))
    todo = [r for r in runs if not os.path.exists(os.path.join(d, f"run_{r:03d}.json"))]
    if todo:
        with mp.get_context(_MP).Pool(parallel, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(_rep_one, [(r, updates, n_dies, dynamic, scheme) for r in todo]):
                pass
    return [json.load(open(os.path.join(d, f"run_{r:03d}.json"))) for r in runs
            if os.path.exists(os.path.join(d, f"run_{r:03d}.json"))]


def load_repeatability(scheme="K"):
    d = rep_dir(scheme)
    if not os.path.isdir(d):
        return []
    return [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")]


# =====================================================================================================================
# 6. Fig. 5: IR maps of one power map with every tile on the cheapest / the most expensive option
# =====================================================================================================================
def extreme_designs(P=None, redo=False):
    """P: W per tile (default: the project power map).  Returns dict with the option names and the static / dynamic maps."""
    path = os.path.join(OUT, "extreme_designs.npz")
    if os.path.exists(path) and not redo and P is None:
        d = np.load(path, allow_pickle=True)
        return {k: d[k].item() if d[k].dtype == object else d[k] for k in d.files}
    env = get_env(); lib = env.lib
    P = lib.P if P is None else P
    c = lib.option_cost()
    out = dict(P_W_cm2=P / lib.tile_cm2)
    for key, a in (("low", int(np.argmin(c))), ("high", int(np.argmax(c)))):
        r = die_ir(env, P, np.full((N, N), a))
        out[f"{key}_name"] = lib.names[a]; out[f"{key}_cost"] = float(c[a])
        out[f"{key}_static"] = r["static"]; out[f"{key}_dynamic"] = r["dynamic"]; out[f"{key}_fit"] = r["fit_ok"]
    np.savez(path, **out)
    return out


# =====================================================================================================================
# 7. Fig. 4: sensitivity of one high-power tile to nTSV pitch, slit length and BSM strap width
# =====================================================================================================================
BASELINE = dict(pitch_um=12.6, slit_nm=420.0, bsm_um=0.224, koz="rect")
SWEEPS = dict(pitch_um=[6.3, 10.08, 12.6, 20.16, 25.2, 50.4],          # divisors of the 100.8 um tile on the 0.126 um slot grid
              slit_nm=[420.0, 630.0, 840.0, 1050.0, 1260.0],          # 40 nm wide Mo slit, length along the rail
              bsm_um=[0.112, 0.224, 0.336, 0.448, 0.560])              # BM1 strap width


def _tile_model(pitch_um, slit_nm, bsm_um, koz):
    import coupled as cp
    from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn
    cfg = bc.load_config(os.path.join(cp.TILES, "config.toml"), **{
        "ntsv.pitches_um": [pitch_um], "ntsv.slit_lengths_nm": [slit_nm], "ntsv.koz": koz, "bsm.width_um": bsm_um})
    pdk = get_lib().pdk
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    t = bt.make_templates(cfg, pdk, der)[0]
    g = bg.build_geometry(der, t, cfg)
    return cfg, der, t, tn.characterize(g, cfg, pdk)


def tile_sensitivity(p_W_cm2=200.0, sweeps=None, redo=False, verbose=True):
    """One tile (1 x 1 domain: the tile, its bumps and the package) at p_W_cm2, 25 C, no temperature feedback.
    One knob changes at a time, the others stay at BASELINE.  Returns a list of rows."""
    path = os.path.join(OUT, f"tile_sensitivity_{p_W_cm2:g}.json")
    if os.path.exists(path) and not redo and sweeps is None:
        return json.load(open(path))
    from bspdn_tiles.domain import Domain
    sweeps = sweeps or SWEEPS
    pdk = get_lib().pdk
    rows = []
    for knob, vals in sweeps.items():
        for v in vals:
            p = dict(BASELINE); p[knob] = v
            t0 = time.time()
            cfg, der, t, m = _tile_model(p["pitch_um"], p["slit_nm"], p["bsm_um"], p["koz"])
            P = np.array([[p_W_cm2 * (der.tile_um * 1e-4) ** 2]])
            D = Domain(cfg, der, [m], np.zeros((1, 1), int), P)
            rs = D.static(); rd = D.dynamic(pdk, rs)
            e = m.extract
            row = dict(knob=knob, value=v, pitch_um=t.pitch, slit_nm=p["slit_nm"], bsm_um=p["bsm_um"], name=t.name,
                       static_mV=float(rs.static_worst.max()), dynamic_mV=float(rd.dyn_worst.max()),
                       r_tsv_ohm=float(t.r_tsv), ntsv=float(e["ntsv"]), cells=int(e["cells"]), sites=int(e["sites"]),
                       cell_loss_pct=100 * (1 - e["cells"] / e["sites"]),
                       util=float(P[0, 0] / get_lib().p_cell / e["cells"]))
            rows.append(row)
            if verbose:
                print(f"{knob} = {v}: static {row['static_mV']:.2f} mV, dynamic {row['dynamic_mV']:.2f} mV "
                      f"({time.time() - t0:.0f} s)", flush=True)
    json.dump(rows, open(path, "w"), indent=1)
    return rows


# =====================================================================================================================
# 8. Appendix Fig. 1: full netlist against the extracted (reduced) model, many power maps
# =====================================================================================================================
def _val_one(i):
    """One random 2 x 2 validation domain (bspdn_tiles.validate.validate_domain, scale 0.1): random keep-out / BSM
    config, random templates of that config (those that keep cells at this scale), random tile power 20-200 W/cm2."""
    from bspdn_tiles import validate as bv
    from bspdn_tiles.geometry import build_geometry
    lib = get_lib()
    rng = np.random.default_rng(700000 + i)
    combos = sorted({(c.ntsv.koz, c.bsm.width_um): k for k, c in enumerate(lib.cfgs)}.items())
    (koz, bw), k = combos[rng.integers(len(combos))]
    cfg0 = lib.cfgs[k]
    cfg, der, tm = bv.setup_scaled(cfg0, lib.pdk, None, n_tiles=2)
    ok = [t.idx for t in tm if bv.fits_scaled(build_geometry(der, t, cfg))]
    A = rng.choice(ok, (2, 2))
    p = rng.uniform(0.2, 2.0, (2, 2))                                        # W/mm2 (= 20-200 W/cm2)
    t0 = time.time()
    o = bv.validate_domain(cfg0, lib.pdk, assignment=A.tolist(), power_W_mm2=p.tolist(), run_spice=False,
                           stitch_check=True, verbose=False)
    return dict(i=i, koz=koz, bsm_um=bw, templates=o["templates"], p_W_cm2=(100 * p).tolist(),
                static_flat=o["static_worst_flat_mV"].tolist(), static_stitched=o["static_worst_stitched_mV"].tolist(),
                static_reduced=np.asarray(o["static_worst_reduced_mV"]).tolist(),
                dyn_flat=o["dyn_worst_flat_mV"].tolist(), dyn_reduced=np.asarray(o["dyn_worst_reduced_mV"]).tolist(),
                elements=o["elements_flat"], t_flat_s=o["t_flat_python_transient_s"], t_reduced_s=o["t_reduced_dynamic_s"],
                time_s=time.time() - t0)


def netlist_validation(n=50, workers=2, redo=False):
    """Full flat netlist (Python sparse MNA; bspdn_tiles checks it against ngspice) vs the reduced tile model used by the
    RL, static and transient, on n random 2 x 2 domains at the validation scale (tile 10.08 um).  Resumable."""
    path = os.path.join(OUT, "netlist_validation.json")
    rows = [] if redo or not os.path.exists(path) else json.load(open(path))
    done = {r["i"] for r in rows}
    todo = [i for i in range(n) if i not in done]
    if todo:
        with mp.get_context(_MP).Pool(workers) as pool:
            for r in pool.imap_unordered(_val_one, todo):
                rows.append(r)
                json.dump(sorted(rows, key=lambda r: r["i"]), open(path, "w"))
    return sorted(rows, key=lambda r: r["i"])[:n]


def netlist_errors(rows=None):
    """Every number the paper quotes from the netlist validation, per tile, in uV (error = model - full netlist).

    The full netlist is built twice by bspdn_tiles.validate.validate_domain:
      *_flat     : rails cut at the tile edges, exactly as in the model  -> checks the reduction itself
      *_stitched : rails continuous across the tile edges (real layout)  -> adds the error of cutting the die into tiles
    The figure uses the first; the second is the limitation quoted in the text (static only, it was not run transient).
    """
    rows = netlist_validation() if rows is None else rows
    t = lambda k: np.concatenate([np.ravel(r[k]) for r in rows])
    full_s, full_d, cont_s = t("static_flat"), t("dyn_flat"), t("static_stitched")
    mod_s, mod_d = t("static_reduced"), t("dyn_reduced")
    err = dict(static=1e3 * (mod_s - full_s), dynamic=1e3 * (mod_d - full_d), static_continuous=1e3 * (mod_s - cont_s))
    summary = {k: dict(mean_uV=float(e.mean()), max_abs_uV=float(np.abs(e).max())) for k, e in err.items()}
    summary.update(n_domains=len(rows), n_tiles=int(full_s.size), full_static_mean_mV=float(full_s.mean()),
                   full_dynamic_mean_mV=float(full_d.mean()),
                   elements_per_domain=float(np.mean([r["elements"] for r in rows])),
                   t_full_transient_s=float(np.mean([r["t_flat_s"] for r in rows])),
                   t_model_dynamic_s=float(np.mean([r["t_reduced_s"] for r in rows])))
    return dict(full_static=full_s, model_static=mod_s, full_dynamic=full_d, model_dynamic=mod_d, err_uV=err,
                summary=summary)


def die_solve_time(n=20, seed=900000):
    """Wall time of one die evaluation of the RL environment (static solve with the electrothermal loop), the call that
    training repeats.  Also the full-netlist size of the die, scaled from the validation domains by area (estimate)."""
    env = get_env()
    P = unseen_maps(1, base=seed)[0]
    env.reset(P=P)
    A = np.zeros(P.shape, int)                         # any design: the solve time does not depend on it
    env._evaluate(A)                                   # warm-up
    t0 = time.perf_counter()
    for _ in range(n):
        env._evaluate(A)
    t = (time.perf_counter() - t0) / n
    rows = netlist_validation()
    lib = get_lib()
    area_ratio = (lib.P.size * lib.tile_cm2) / (4 * (lib.tile_cm2 * 0.1 ** 2))   # die / 2 x 2 domain of 0.1-scale tiles
    return dict(t_die_eval_s=t, elements_die_estimate=float(np.mean([r["elements"] for r in rows]) * area_ratio))


# =====================================================================================================================
# 9. Appendix Fig. 2: compact RC model against the package FEM, many power maps
# =====================================================================================================================
def rc_vs_fem(n=50, package=PACKAGE, board=BOARD, base=800000, redo=False, verbose=True):
    """Same power maps as the RL training distribution (seeds base + i, never used in training).  Heat only in the FEOL
    (the PDN losses are < 1 % of the power and identical for both models).  Reference keff (as the RL Green's matrix).
    RC = one die node (bspdn_coupled.RCThermal, die-mean FEOL T); FEM = tile-mean and max of the FEOL layer."""
    path = os.path.join(OUT, f"rc_vs_fem_{_tag(package)}_{board}.json")
    rows = [] if redo or not os.path.exists(path) else json.load(open(path))
    if len(rows) >= n:
        return rows[:n]
    patch_tim()
    import coupled as cp, env as en
    lib = get_lib()
    pk = cp.fem(package, board)
    rc = cp.RCThermal(package, board)
    z = np.zeros((N, N))
    for i in range(len(rows), n):
        P = en.random_map(lib, np.random.default_rng(base + i))
        src = {r: z.copy() for r in cp.ROLES}; src["feol"] = P.copy()
        t0 = time.time()
        f = pk.solve(src); c = rc.solve(src)
        rows.append(dict(seed=base + i, P_W=float(P.sum()), peak_W_cm2=float(P.max() / lib.tile_cm2),
                         fem_T_max=f["T_feol_max"], fem_T_mean=f["T_feol_mean"], fem_T_tile_max=float(f["Tl"]["feol"].max()),
                         rc_T_mean=c["T_feol_mean"], T_amb=cp.st.T_AMB))
        json.dump(rows, open(path, "w"))
        if verbose:
            r = rows[-1]
            print(f"map {i}: FEM max {r['fem_T_max']:.2f}, FEM mean {r['fem_T_mean']:.2f}, RC {r['rc_T_mean']:.2f} C "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return rows


# =====================================================================================================================
# 10. Fig. 6: package FEM of the project design (lidless), temperature field for the maps and the profiles
# =====================================================================================================================
def thermal_snapshot(package=PACKAGE, board=BOARD, redo=False):
    """Package FEM of the project's power map with the summary design of bspdn_coupled (as in the reported lidless run),
    heat from the full electrical solve (cells + every PDN loss), 25 C power.  Returns the bspdn_coupled snapshot."""
    path = os.path.join(OUT, f"thermal_snapshot_{_tag(package)}_{board}.pkl")
    if os.path.exists(path) and not redo:
        return pickle.load(open(path, "rb"))
    patch_tim()
    import coupled as cp
    ctx = cp.Ctx(verbose=False)
    A = cp.design_assignment(ctx, "summary")
    E0 = cp.electrical(ctx, A)
    tab = cp.keff_table(ctx, verbose=False)
    src = cp.sources(E0)
    pk = cp.fem(package, board, A, tab, ctx.names)
    r = pk.solve(src)
    snap = cp.snapshot(pk, E0, src, A, tab, ctx.names, label=f"{package}_{board}")
    rc = cp.RCThermal(package, board, keff=cp.mean_keff(tab, ctx.names, A)).solve(src)
    out = dict(snap=snap, T_feol_max=r["T_feol_max"], T_feol_mean=r["T_feol_mean"], up_fraction=r["up_fraction"],
               rc_T_mean=rc["T_feol_mean"], P_W=r["P_W"])
    pickle.dump(out, open(path, "wb"))
    return out


# =====================================================================================================================
# 11. one episode step by step (between Fig. 9 and Fig. 10): IR map and design after every step
# =====================================================================================================================
def episode_steps(name="main", seed=900101, redo=False, scheme="K"):
    """The trained policy (greedy) on one unseen die.  Step 0 = the start design (cheapest that fits the cells);
    steps 1..T = after each action of the policy.  Per step: design (option per tile), static IR map (mV, what the reward
    sees, temperature feedback lagged one step as in training), die reward, design cost, nTSV count."""
    path = os.path.join(OUT, f"episode_{name}_{seed}.npz")
    if os.path.exists(path) and not redo:
        d = np.load(path, allow_pickle=True)
        return d["out"].item()
    import env as en
    env = get_env(scheme=scheme); lib = env.lib
    agent = load_agent(name)
    P = en.random_map(lib, np.random.default_rng(seed))
    o = env.reset(P=P)
    M = env.mask.reshape(-1, env.k)
    m = env.m
    steps = [dict(step=0, A=m["A"].copy(), drop=m["drop"].copy(), dT=m["dT"].copy(), cost=m["cost"],
                  design=m["design_cost"], ntsv=m["ntsv"], reward=float(-m["tile_cost"].sum()))]
    done = False
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a)
        steps.append(dict(step=env.t, A=m["A"].copy(), drop=m["drop"].copy(), dT=m["dT"].copy(), cost=m["cost"],
                          design=m["design_cost"], ntsv=m["ntsv"], reward=float(r.sum())))
    opt = [dict(pitch=o_.pitch, slit=o_.slit_nm, koz=o_.keepout, bsm=o_.bsm_w) for o_ in lib.opts]
    out = dict(seed=seed, P_W_cm2=P / lib.tile_cm2, steps=steps, options=opt, budget=env.rl["budgets"]["ir_budget_mV"])
    np.savez(path, out=np.array(out, dtype=object))
    return out


# =====================================================================================================================
# 12. electro-thermal feedback iterations (package FEM): T -> leakage(T), R(T) -> IR drop and power -> T
# =====================================================================================================================
def electrothermal_iterations(n_iter=3, package=PACKAGE, board=BOARD, redo=False):
    """bspdn_coupled.electrothermal on the project power map with the summary design (as thermal_snapshot / the reported
    lidless run).  Iteration 0 = electrical solve at 25 C then FEM; iterations 1..n_iter = feedback loops (leakage(T) on
    the power map, R(T) on every drop and metal loss, re-solved, FEM again).  Per iteration: scalars and the tile maps of
    the worst static IR drop and of the FEOL temperature that this iteration produced."""
    path = os.path.join(OUT, f"electrothermal_{_tag(package)}_{board}_{n_iter}.pkl")
    if os.path.exists(path) and not redo:
        return pickle.load(open(path, "rb"))
    patch_tim()
    import coupled as cp
    ctx = cp.Ctx(verbose=False)
    A = cp.design_assignment(ctx, "summary")
    E0 = cp.electrical(ctx, A)
    tab = cp.keff_table(ctx, verbose=False)
    pk = cp.fem(package, board, A, tab, ctx.names)
    et = cp.electrothermal(ctx, A, pk, n_iter=n_iter, E0=E0, verbose=True)
    hist = []
    for h in et["history"]:
        hist.append({k: (np.asarray(v, float) if k in ("drop", "Tl_feol", "Tl_used_feol") else v) for k, v in h.items()})
    out = dict(history=hist, loop_gain=float(et["loop_gain"]), runaway=bool(et["runaway"]),
               converged_dT_last_K=float(et["converged_dT_last_K"]),
               budget_mV=float(ctx.cfg.constraints.ir_budget_static_mV), package=package, board=board)
    pickle.dump(out, open(path, "wb"))
    return out
