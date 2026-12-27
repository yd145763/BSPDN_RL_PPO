"""thermal_advisor.py -- the step after the PPO design: if the die is too hot, suggest a scaled power map.

The nTSV design cannot cool the die (no knob moves dT by more than 0.01 K, README "Limits"); only the power can.  So after
PPO has designed the BSPDN for a power map P, this step checks the peak rise.  If it is over the target (default
15 K = rl_config [advisor] dT_target_K, the M1.2 limit), it scales the power of every tile by its own factor s_t so the
hottest tile meets the target with as much of the work kept as possible.  Then PPO designs the BSPDN again for the new
map and the IR drop and temperature are re-checked on the same fast model as the RL (search.settle).

Thermal model (the env's own):  T = 25 C + G @ p,   p_t = (P_t - leak0_t) s_t + leak0_t f_leak(T_t)
    G = 100 x 100 Green's matrix of the 1 mm package (thermal_green.py); leak0 = leakage of the placed cells at 25 C
    (they still leak when they do less work, so leakage is not scaled).
Limits per tile: 0 <= s_t <= 1 + max_up, and the cell utilisation stays <= max_util for the tile's design.

Methods ([advisor] method):
    "rebalance" : linear program, keep the most work with every tile <= target; cool tiles may take up to +max_up
    "throttle"  : the same, cuts only (s <= 1)
    "gradual"   : the step-by-step loop: find the hottest tiles (within 0.3 K of the peak); column t of G says how much
                  tile t heats them; cut every tile that heats them at least half as much as the worst one by up to
                  2 % (5 % while > 5 K away), in proportion; re-solve; repeat until the peak meets the target.
    "uniform"   : the same cut on every tile (for comparison only).

    from thermal_advisor import advise
    r = advise(env, agent, P)                 # PPO design -> check -> scaled map -> PPO redesign -> re-check
    r["P_new"], r["s"], r["before"], r["after"]
"""
from __future__ import annotations
import numpy as np
import env as en
import search as se

N = 10


def config(rl):
    a = dict(dT_target_K=rl["budgets"]["dT_limit_K"], method="rebalance", max_up=0.3, redesign=True, rounds=3)
    a.update(rl.get("advisor", {}))
    return a


class TileModel:
    """The env's thermal model for one power map P and one design A, with a work multiplier per tile."""

    def __init__(self, env, P, A, max_up=0.3):
        self.env, self.G = env, env.G
        lib = env.lib
        self.P = np.asarray(P, float)
        self.leak0 = np.minimum(lib.cells[np.asarray(A, int)] * env.leak_cell, self.P)
        self.dyn = self.P - self.leak0
        cells = lib.cells[np.asarray(A, int)]
        s_fit = env.rl["budgets"]["max_util"] * cells * lib.p_cell / np.maximum(self.P, 1e-15)   # s at the utilisation limit
        self.hi = np.minimum(1 + max_up, np.maximum(1.0, s_fit)).ravel()

    def power(self, s):
        return self.dyn * np.asarray(s).reshape(N, N) + self.leak0

    def evaluate(self, s, n_iter=8):
        s = np.asarray(s, float).reshape(N, N)
        T = np.full((N, N), en.T_AMB)
        for _ in range(n_iter):
            p = self.dyn * s + self.leak0 * en.leak_factor(T)
            T = en.T_AMB + (self.G @ p.ravel()).reshape(N, N)
        return dict(T=T, dT_max=float(T.max() - en.T_AMB), work=float((self.dyn * s).sum()))

    def sens(self, s, T):
        return self.G * self.dyn.ravel()[None, :]             # dT_i / ds_t (leakage held)


def _optimal(m, target, throttle=False, n_slp=5):
    from scipy.optimize import linprog
    n = N * N; W = m.dyn.ravel()
    hi = np.ones(n) if throttle else m.hi
    s = np.ones(n); shift = 0.0
    for _ in range(n_slp):
        r = m.evaluate(s)
        A = m.sens(s, r["T"])
        b = (en.T_AMB + target - shift) - r["T"].ravel() + A @ s
        c = np.r_[-W, 1e-3 * W.mean() * np.ones(n)]          # most work, then the smallest change
        I = np.eye(n)
        res = linprog(c, A_ub=np.block([[A, np.zeros_like(A)], [I, -I], [-I, -I]]), b_ub=np.r_[b, np.ones(n), -np.ones(n)],
                      bounds=list(zip(np.zeros(n), hi)) + [(0, None)] * n, method="highs")
        if not res.success:
            break
        s = res.x[:n]
        over = m.evaluate(s)["dT_max"] - target
        if over > 0:
            shift += over + 0.01
    return s


def _gradual(m, target, step=0.02, hot_band=0.3, involve=0.5, max_steps=2000):
    s = np.ones(N * N)
    for _ in range(max_steps):
        r = m.evaluate(s)
        if r["dT_max"] <= target + 1e-6:
            break
        T = r["T"].ravel()
        g = m.sens(s, r["T"])[T >= T.max() - hot_band].mean(axis=0)
        can = s > 1e-6
        gmax = g[can].max()
        donors = can & (g >= involve * gmax)
        st = step * (2.5 if r["dT_max"] - target > 5 else 1.0)
        s[donors] = np.maximum(s[donors] - st * g[donors] / gmax, 0.0)
    return s


def _uniform(m, target):
    a, b = 0.0, 1.0
    if m.evaluate(np.ones(N * N))["dT_max"] <= target:
        return np.ones(N * N)
    while b - a > 1e-4:
        c = 0.5 * (a + b)
        a, b = (c, b) if m.evaluate(np.full(N * N, c))["dT_max"] <= target else (a, c)
    return np.full(N * N, a)


def scale_map(env, P, A, dT_target=15.0, method="rebalance", max_up=0.3):
    """Work multiplier per tile (10 x 10) for power map P with design A, so the peak rise meets dT_target."""
    m = TileModel(env, P, A, max_up)
    s = {"rebalance": lambda: _optimal(m, dT_target), "throttle": lambda: _optimal(m, dT_target, throttle=True),
         "gradual": lambda: _gradual(m, dT_target), "uniform": lambda: _uniform(m, dT_target)}[method]()
    return np.asarray(s).reshape(N, N), m


def _metrics(env, m, P):
    lib = env.lib
    return dict(P_W=float(P.sum()), peak_W_cm2=float(P.max() / lib.tile_cm2), worst_mV=m["worst_mV"], dT_max=m["dT_max"],
                max_util=m["max_util"], mean_util=float(m["util"].mean()), ntsv=m["ntsv"], design_cost=m["design_cost"],
                tiles_over_25mV=int((m["drop"] > env.rl["budgets"]["ir_budget_mV"]).sum()),
                ir_limit_ok=m["limit_ok"], fit_ok=m["fit_ok"])


def advise(env, agent, P, dT_target=None, method=None, max_up=None, redesign=None, rounds=None, A=None):
    """PPO design of P, then (if too hot) the scaled map, PPO redesign and re-check.  Arguments left None come from
    rl_config [advisor].  Returns a dict: A, m (PPO on P), s, P_new, A_new, m_new, before / after summaries, rounds."""
    cfg = config(env.rl)
    dT_target = cfg["dT_target_K"] if dT_target is None else dT_target
    method = method or cfg["method"]; max_up = cfg["max_up"] if max_up is None else max_up
    redesign = cfg["redesign"] if redesign is None else redesign; rounds = rounds or cfg["rounds"]
    P = np.asarray(P, float)
    A = se.policy_design(env, agent, P) if A is None else np.asarray(A, int)
    env.reset(P=P); m = se.settle(env, A)
    out = dict(dT_target=dT_target, method=method, max_up=max_up, A=A, m=m, before=_metrics(env, m, P))
    if m["dT_max"] <= dT_target:
        out.update(s=np.ones((N, N)), P_new=P, A_new=A, m_new=m, after=out["before"], rounds=0, changed=False)
        return out
    s_tot = np.ones((N, N)); A_cur, P_cur = A, P
    for k in range(rounds):
        s, _ = scale_map(env, P_cur, A_cur, dT_target, method, max_up)
        s_tot = s_tot * s
        P_new = (P - np.minimum(env.lib.cells[A] * env.leak_cell, P)) * s_tot + np.minimum(env.lib.cells[A] * env.leak_cell, P)
        A_new = se.policy_design(env, agent, P_new) if redesign else A
        env.reset(P=P_new); m_new = se.settle(env, A_new)
        A_cur, P_cur = A_new, P_new
        if m_new["dT_max"] <= dT_target + 0.05:              # leakage of a new design can move dT a little: re-advise
            break
    W0 = float((P - np.minimum(env.lib.cells[A] * env.leak_cell, P)).sum())
    out.update(s=s_tot, P_new=P_new, A_new=A_new, m_new=m_new, after=_metrics(env, m_new, P_new), rounds=k + 1, changed=True,
               work_kept=float(((P - np.minimum(env.lib.cells[A] * env.leak_cell, P)) * s_tot).sum()) / W0)
    return out
