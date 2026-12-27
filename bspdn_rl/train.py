"""train.py -- train the per-tile PPO policy on random power maps (fast model), one policy per package.

    python train.py                  # package from rl_config.toml [train]
    python train.py lidless

Writes out/policy_<package>.npz and out/train_<package>.json (learning curve).
"""
from __future__ import annotations
import os, sys, json, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb
import env as en
import agent as ag

_W = {}


def _init(package, rl=None):
    lib = lb.Lib(rl=rl, verbose=False)
    _W["env"] = en.BSPDNEnv(lib, package)
    _W["agent"] = None


def _episode(args):
    params, seed, greedy = args
    env = _W["env"]
    if _W["agent"] is None:
        _W["agent"] = ag.Agent(params["mu"].size, params["k"])
    agent = _W["agent"]; agent.set_params(params)
    rng = np.random.default_rng(seed)
    o = env.reset(rng=rng)
    M = env.mask.reshape(-1, env.k)
    traj = dict(obs=[], act=[], logp=[], rew=[], mask=M)
    m0 = env.m
    done = False
    while not done:
        a, lp = agent.act(o, M, rng, greedy=greedy)
        o2, r, done, m = env.step(a)
        traj["obs"].append(o); traj["act"].append(a); traj["logp"].append(lp); traj["rew"].append(r.ravel())
        o = o2
    info = {k: m[k] for k in ("cost", "design_cost", "worst_mV", "dT_max", "ntsv", "ir_ok", "limit_ok", "dT_ok", "fit_ok",
                              "peak_W_cm2", "max_util")}
    info["start_cost"] = m0["cost"]
    return traj, info


def train(package=None, rl=None, verbose=True, name=None, ckpt_at=()):
    lib = lb.Lib(rl=rl, verbose=verbose)
    rl = lib.rl
    T = rl["train"]
    package = package or T["package"]
    env = en.BSPDNEnv(lib, package)
    o = env.reset(rng=np.random.default_rng(0))
    agent = ag.Agent(o.shape[1], lib.k, lr=T["lr"], seed=T["seed"])
    # observation normalisation from a few random-design episodes
    rng = np.random.default_rng(T["seed"])
    X = []
    for e in range(6):
        o = env.reset(rng=rng); X.append(o)
        for _ in range(env.T_steps):
            a = np.array([rng.choice(np.flatnonzero(m)) for m in env.mask.reshape(-1, lib.k)])
            o, *_ = env.step(a); X.append(o)
    agent.update_norm(np.concatenate(X))
    W = T["workers"]
    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    pool = ctx.Pool(W, initializer=_init, initargs=(package, rl)) if W > 1 else None
    if pool is None:
        _init(package, rl)
    log = []
    t0 = time.time()
    scale = 10.0                                                       # reward scale for the value net
    for it in range(T["updates"]):
        if it == 0 and 0 in ckpt_at:
            save(agent, package, [], name=f"{name or package}_untrained")
        params = agent.get_params()
        jobs = [(params, int(T["seed"] * 100000 + it * 1000 + e), False) for e in range(T["episodes_per_update"])]
        res = pool.map(_episode, jobs) if pool else list(map(_episode, jobs))
        O, A, LP, MK, RET = [], [], [], [], []
        for traj, info in res:
            G = np.zeros_like(traj["rew"][0])
            rets = []
            for r in reversed(traj["rew"]):
                G = r / scale + T["gamma"] * G
                rets.append(G)
            rets.reverse()
            for s in range(len(traj["obs"])):
                O.append(traj["obs"][s]); A.append(traj["act"][s]); LP.append(traj["logp"][s]); MK.append(traj["mask"])
                RET.append(rets[s])
        O, A, LP, MK, RET = map(np.concatenate, (O, A, LP, MK, RET))
        st = agent.ppo_update(O, A, LP, MK, RET, clip=T["clip"], epochs=T["epochs"], ent=T["entropy"], rng=rng)
        inf = [i for _, i in res]
        row = dict(update=it, time_s=time.time() - t0,
                   cost=float(np.mean([i["cost"] for i in inf])), start_cost=float(np.mean([i["start_cost"] for i in inf])),
                   design=float(np.mean([i["design_cost"] for i in inf])),
                   ir_ok=float(np.mean([i["ir_ok"] for i in inf])), fit_ok=float(np.mean([i["fit_ok"] for i in inf])),
                   worst_mV=float(np.mean([i["worst_mV"] for i in inf])), entropy=float(st[2]), v_loss=float(st[1]))
        log.append(row)
        if verbose and (it % 5 == 0 or it == T["updates"] - 1):
            print(f"upd {it:3d}  {row['time_s']:5.0f} s  cost {row['cost']:7.1f} (start {row['start_cost']:7.1f})  design {row['design']:6.1f}"
                  f"  IR ok {row['ir_ok']:.2f}  worst {row['worst_mV']:5.1f} mV  H {row['entropy']:.2f}  vloss {row['v_loss']:.3f}", flush=True)
        if it in ckpt_at:
            save(agent, package, log, name=f"{name or package}_u{it}")
        if it % 10 == 0 or it == T["updates"] - 1:
            save(agent, package, log, name=name)
    if pool:
        pool.close()
    return agent, log


def save(agent, package, log, name=None):
    p = agent.get_params()
    np.savez(os.path.join(lb.OUT, f"policy_{name or package}.npz"), mu=p["mu"], sd=p["sd"], k=p["k"],
             **{f"pi{i}": w for i, w in enumerate(p["pi"])}, **{f"v{i}": w for i, w in enumerate(p["v"])})
    json.dump(log, open(os.path.join(lb.OUT, f"train_{name or package}.json"), "w"), indent=0)


def load_agent(package):
    d = np.load(os.path.join(lb.OUT, f"policy_{package}.npz"))      # package or a checkpoint name
    pi = [d[f"pi{i}"] for i in range(6)]; v = [d[f"v{i}"] for i in range(6)]
    a = ag.Agent(d["mu"].size, int(d["k"]))
    a.set_params(dict(pi=pi, v=v, mu=d["mu"], sd=d["sd"]))
    return a


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else None)
