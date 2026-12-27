"""env.py -- the RL environment: one 10 x 10 die, every tile picks one design option (library.Lib) per step.

State (per tile, all tiles at once; a shared per-tile policy reads it):
    the power map (own tile, 4 neighbours, 3 x 3 mean, die mean), the cell demand, position on the die, package,
    the current design (one-hot) and the last IR drop and temperature of the tile and its neighbours, the step.
Action:  one option per tile (MultiDiscrete 100 x 24).  Options whose cell utilisation would exceed max_util are masked;
         when no option fits a tile, all are allowed and the tile pays p_util.
Step:    fast model of the whole die, with temperature feedback:
           P_hot  = P + leak0 (leak_factor(T_prev) - 1)                  leakage(T), Lim 2013 (lagged one step)
           drop   = domain static solve (bspdn_tiles, exact at DC) at P_hot, x (1 + beta (T - 25 C))     R(T)
           T      = 25 C + G @ P_hot                                     G = FEM Green's matrix (thermal_green.py)
Reward:  per tile, minus [design cost + IR / dT / fit penalties] (rl_config [cost]); the die reward is their sum.
"""
from __future__ import annotations
import numpy as np
import thermal_green as tg

N = 10
T_AMB = 25.0


def leak_factor(T):
    import electrothermal as et                       # bspdn_thermal/electrothermal.py (same law as the coupled loop)
    return et.leak_factor(T)


# ---------------------------------------------------------------------------------------------------------------------
# power maps
# ---------------------------------------------------------------------------------------------------------------------
def random_map(lib, rng):
    M = lib.rl["maps"]
    if rng.random() < M["p_project_map"]:
        P = lib.P.copy()
        s = rng.uniform(*M["peak_W_cm2"]) / (P.max() / lib.tile_cm2)
        return P * s
    c = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(c, c)
    d = np.full((N, N), rng.uniform(*M["background_frac"]))
    for _ in range(rng.integers(M["n_hotspots"][0], M["n_hotspots"][1] + 1)):
        d += rng.uniform(0.3, 1.0) * np.exp(-((X - rng.uniform(.1, .9)) ** 2 + (Y - rng.uniform(.1, .9)) ** 2)
                                            / (2 * rng.uniform(*M["sigma_frac"]) ** 2))
    peak = rng.uniform(*M["peak_W_cm2"])
    return d / d.max() * peak * lib.tile_cm2                 # W per tile


# ---------------------------------------------------------------------------------------------------------------------
class BSPDNEnv:
    def __init__(self, lib, package=None, G=None):
        self.lib = lib
        self.rl = lib.rl
        self.package = package or self.rl["train"]["package"]
        self.G = tg.load(self.package, "h10") if G is None else G
        self.k = lib.k
        self.vdd = lib.pdk.vdd
        self.opt_cost = lib.option_cost()
        self.leak_cell = lib.pdk.i_leak * self.vdd                # W per placed cell at 25 C
        o = lib.opts
        bw = sorted({p.bsm_w for p in o}); pi = sorted({p.pitch for p in o}); sl = sorted({p.slit_nm for p in o})
        # compact option features (used in the observation of the current design)
        self.opt_feat = np.array([[pi.index(p.pitch) / max(len(pi) - 1, 1), sl.index(p.slit_nm) / max(len(sl) - 1, 1),
                                   float(p.keepout == "none"), bw.index(p.bsm_w) / max(len(bw) - 1, 1), p.lost_frac * 4]
                                  for p in o], np.float32)
        I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        self.edge = (np.minimum(np.minimum(I, N - 1 - I), np.minimum(J, N - 1 - J)) / (N / 2 - 1)).astype(np.float32)
        self.p_ref = 200.0 * lib.tile_cm2                         # W per tile at 200 W/cm2
        self.T_steps = self.rl["train"]["steps_per_ep"]

    # ------------------------------------------------------------------------------------------------------------
    def reset(self, P=None, rng=None, A0=None):
        rng = rng or np.random.default_rng()
        self.P = random_map(self.lib, rng) if P is None else np.asarray(P, float)
        self.n_req = self.P / self.lib.p_cell
        self.util_opt = self.n_req[..., None] / self.lib.cells[None, None, :]          # (n, n, k)
        umax = self.rl["budgets"]["max_util"]
        ok = self.util_opt <= umax
        none_fit = ~ok.any(-1)
        ok[none_fit] = True
        self.mask = ok
        self.none_fit = none_fit
        # start: cheapest option that fits
        order = np.argsort(self.opt_cost, kind="stable")
        if A0 is None:
            A0 = np.zeros((N, N), int)
            for i in range(N):
                for j in range(N):
                    A0[i, j] = next(a for a in order if self.mask[i, j, a])
        self.T = T_AMB + (self.G @ self.P.ravel()).reshape(N, N)
        self.t = 0
        self.m = self._evaluate(np.asarray(A0, int))
        return self.obs()

    def _evaluate(self, A):
        """Fast die model with temperature feedback (lagged by one step).  Returns the metrics dict."""
        lib, B, C = self.lib, self.rl["budgets"], self.rl["cost"]
        leak0 = self.lib.cells[A] * self.leak_cell
        if self.rl["physics"]["leakage_feedback"]:
            P_hot = self.P + leak0 * (leak_factor(self.T) - 1)
        else:
            P_hot = self.P
        from bspdn_tiles.domain import Domain
        res = Domain(lib.cfg, lib.der, lib.models, A, P_hot).static()
        T = T_AMB + (self.G @ P_hot.ravel()).reshape(N, N)
        drop = res.static_worst * (1 + self.rl["physics"]["beta_per_K"] * (T - T_AMB))
        dT = T - T_AMB
        util = self.n_req / lib.cells[A]
        lim = B["ir_limit_pct"] / 100 * self.vdd * 1e3
        pen_ir = C["p_ir"] * np.maximum(0, drop / B["ir_budget_mV"] - 1) + C["p_ir_limit"] * np.maximum(0, drop / lim - 1)
        pen_dT = C["p_dT"] * np.maximum(0, dT / B["dT_limit_K"] - 1)
        pen_u = C["p_util"] * np.maximum(0, util / B["max_util"] - 1)
        design = self.opt_cost[A]
        tile_cost = design + pen_ir + pen_dT + pen_u
        self.T = T
        return dict(A=A.copy(), drop=drop, T=T, dT=dT, util=util, P_hot=P_hot, design=design, pen_ir=pen_ir, pen_dT=pen_dT,
                    pen_u=pen_u, tile_cost=tile_cost, cost=float(tile_cost.sum()), design_cost=float(design.sum()),
                    worst_mV=float(drop.max()), worst_pct=float(drop.max() / self.vdd / 10), dT_max=float(dT.max()),
                    ntsv=float(lib.ntsv[A].sum()), cells_lost=float((lib.opts[0].sites - lib.cells[A]).sum()),
                    max_util=float(util.max()), ir_ok=bool((drop <= B["ir_budget_mV"]).all()),
                    limit_ok=bool((drop <= lim).all()), dT_ok=bool((dT <= B["dT_limit_K"]).all()),
                    fit_ok=bool((util <= B["max_util"]).all()), peak_W_cm2=float(self.P.max() / lib.tile_cm2))

    def step(self, A):
        self.t += 1
        self.m = self._evaluate(np.asarray(A, int).reshape(N, N))
        r = -self.m["tile_cost"]
        done = self.t >= self.T_steps
        return self.obs(), r, done, self.m

    # ------------------------------------------------------------------------------------------------------------
    def obs(self):
        m, B = self.m, self.rl["budgets"]
        p = (self.P / self.p_ref).astype(np.float32)

        def nb(x):
            xp = np.pad(x, 1, mode="edge")
            return (xp[:-2, 1:-1] + xp[2:, 1:-1] + xp[1:-1, :-2] + xp[1:-1, 2:]) / 4

        def box(x):
            xp = np.pad(x, 1, mode="edge")
            return sum(xp[a:a + N, b:b + N] for a in range(3) for b in range(3)) / 9

        d = (m["drop"] / B["ir_budget_mV"]).astype(np.float32)
        t = (m["dT"] / B["dT_limit_K"]).astype(np.float32)
        u_best = np.where(self.mask, self.util_opt, np.inf).min(-1) / B["max_util"]
        feats = [p, nb(p), box(p), np.full_like(p, p.mean()), p.max() * np.ones_like(p),
                 (self.n_req / self.lib.opts[0].sites / B["max_util"]).astype(np.float32), u_best.astype(np.float32),
                 self.none_fit.astype(np.float32), self.edge,
                 np.full_like(p, float(self.package == "lidless")),
                 d, nb(d), np.full_like(p, d.max()), t, np.full_like(p, t.max()),
                 np.full_like(p, self.t / self.T_steps)]
        F = np.stack(feats, -1)
        F = np.concatenate([F, self.opt_feat[m["A"]], np.eye(self.k, dtype=np.float32)[m["A"]]], -1)
        return F.reshape(N * N, -1).astype(np.float32)
