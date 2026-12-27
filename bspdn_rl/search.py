"""search.py -- non-RL references on the same fast model and the same cost, to judge the RL design.

cheapest_fit(env)        every tile: the cheapest option that fits its cells (the start of every episode)
local_search(env, A)     coordinate descent: tile by tile, try every allowed option, keep the best die cost; repeat
                         until no tile improves (about 2 min per sweep on a 10 x 10 die; the RL policy takes ~0.2 s)
settle(env, A)           metrics of A with the temperature feedback converged (the env lags T by one step)
"""
from __future__ import annotations
import numpy as np


def settle(env, A, n=3):
    for _ in range(n):
        m = env._evaluate(np.asarray(A, int))
    return m


def cheapest_fit(env):
    order = np.argsort(env.opt_cost, kind="stable")
    A = np.zeros((10, 10), int)
    for i in range(10):
        for j in range(10):
            A[i, j] = next(a for a in order if env.mask[i, j, a])
    return A


def policy_design(env, agent, P):
    o = env.reset(P=P)
    M = env.mask.reshape(-1, env.k)
    done = False
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a)
    return m["A"].copy()


def local_search(env, A, sweeps=3, verbose=True):
    A = np.array(A, int)
    best = settle(env, A)["cost"]
    for s in range(sweeps):
        improved = 0
        # worst tiles first
        m = settle(env, A, 1)
        order = np.argsort(-m["tile_cost"].ravel())
        for t in order:
            i, j = divmod(int(t), 10)
            for a in np.flatnonzero(env.mask[i, j]):
                if a == A[i, j]:
                    continue
                B = A.copy(); B[i, j] = a
                c = settle(env, B, 1)["cost"]
                if c < best - 1e-9:
                    A, best, improved = B, c, improved + 1
        if verbose:
            print(f"  local search sweep {s}: cost {best:.2f}, {improved} tiles changed", flush=True)
        if not improved:
            break
    return A
