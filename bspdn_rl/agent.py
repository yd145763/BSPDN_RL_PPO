"""agent.py -- a shared per-tile policy trained with PPO, in plain numpy (no torch needed).

Every tile is one "agent" with the same network: it reads its own row of the observation (its tile, its neighbours,
the die summary, its current design and last IR drop / temperature) and picks one design option.  Because the reward is
per tile (its own design cost + its own IR / dT / fit penalties), each tile gets its own credit, and one die episode
gives 100 training samples per step.  The policy works for any power map and any die size in tiles.

    pi(a | s) = masked softmax(MLP_pi(s))        MLP: in -> 64 -> 64 -> k, tanh
    V(s)      = MLP_v(s)                         per-tile return to go
    PPO clipped objective + entropy bonus, Adam.
"""
from __future__ import annotations
import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.W, self.b = [], []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            s = np.sqrt(2.0 / a) if i < len(sizes) - 2 else out_scale / np.sqrt(a)
            self.W.append(rng.normal(0, s, (a, b)).astype(np.float64)); self.b.append(np.zeros(b))

    @property
    def params(self):
        return self.W + self.b

    def forward(self, x):
        self.h = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self.h.append(x)
        return x

    def backward(self, g):
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (1 - self.h[i + 1] ** 2)
            gW[i] = self.h[i].T @ g; gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, max_norm=1.0):
        n = np.sqrt(sum((g ** 2).sum() for g in grads))
        if n > max_norm:
            grads = [g * max_norm / n for g in grads]
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def masked_softmax(z, mask):
    z = np.where(mask, z, -1e9)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(-1, keepdims=True)


class Agent:
    def __init__(self, n_in, k, hidden=64, lr=3e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.k = k
        self.pi = MLP([n_in, hidden, hidden, k], rng, out_scale=0.01)
        self.v = MLP([n_in, hidden, hidden, 1], rng, out_scale=1.0)
        self.opt_pi, self.opt_v = Adam(self.pi.params, lr), Adam(self.v.params, lr)
        self.obs_mu = np.zeros(n_in); self.obs_sd = np.ones(n_in); self.n_obs = 0

    # running observation normalisation
    def update_norm(self, X):
        n = len(X); mu = X.mean(0); var = X.var(0)
        if self.n_obs == 0:
            self.obs_mu, self.obs_sd = mu, np.sqrt(var + 1e-6)
        else:
            tot = self.n_obs + n
            d = mu - self.obs_mu
            m = self.obs_mu + d * n / tot
            v = (self.obs_sd ** 2 * self.n_obs + var * n + d ** 2 * self.n_obs * n / tot) / tot
            self.obs_mu, self.obs_sd = m, np.sqrt(v + 1e-6)
        self.n_obs += n

    def norm(self, X):
        return np.clip((X - self.obs_mu) / self.obs_sd, -10, 10)

    def act(self, obs, mask, rng=None, greedy=False):
        p = masked_softmax(self.pi.forward(self.norm(obs)), mask)
        if greedy:
            a = p.argmax(-1)
        else:
            u = (rng or np.random.default_rng()).random((len(p), 1))
            a = np.minimum((p.cumsum(-1) < u).sum(-1), self.k - 1)
            a = np.where(mask[np.arange(len(a)), a], a, p.argmax(-1))
        return a, np.log(p[np.arange(len(a)), a] + 1e-12)

    def value(self, obs):
        return self.v.forward(self.norm(obs))[:, 0]

    def get_params(self):
        return dict(pi=[p.copy() for p in self.pi.params], v=[p.copy() for p in self.v.params],
                    mu=self.obs_mu.copy(), sd=self.obs_sd.copy(), k=self.k)

    def set_params(self, d):
        for p, q in zip(self.pi.params, d["pi"]): p[...] = q
        for p, q in zip(self.v.params, d["v"]): p[...] = q
        self.obs_mu, self.obs_sd = d["mu"].copy(), d["sd"].copy()

    # ------------------------------------------------------------------------------------------------------------
    def ppo_update(self, obs, act, logp_old, mask, ret, clip=0.2, epochs=4, ent=0.01, batch=2048, rng=None):
        rng = rng or np.random.default_rng()
        Xn = self.norm(obs)
        adv = ret - self.v.forward(Xn)[:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs); stats = []
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]; nb = len(b)
                X, a, lo, M, A, R = Xn[b], act[b], logp_old[b], mask[b], adv[b], ret[b]
                z = self.pi.forward(X)
                p = masked_softmax(z, M)
                lp = np.log(p[np.arange(nb), a] + 1e-12)
                ratio = np.exp(lp - lo)
                unclipped = ratio * A; clipped = np.clip(ratio, 1 - clip, 1 + clip) * A
                use = unclipped <= clipped                       # gradient flows where min() picks the unclipped term
                # d(-L)/d lp = -A * ratio  (where unclipped is active)
                g_lp = np.where(use, -A * ratio, 0.0) / nb
                onehot = np.zeros_like(p); onehot[np.arange(nb), a] = 1
                gz = g_lp[:, None] * (onehot - p)
                # entropy H = -sum p log p ; dH/dz = -p (log p + H)
                logp = np.log(p + 1e-12) * M
                H = -(p * logp).sum(-1)
                gz += ent * (p * (logp + H[:, None])) / nb          # gradient of (-ent * H)
                gz = gz * M
                self.opt_pi.step(self.pi.backward(gz))
                v = self.v.forward(X)[:, 0]
                self.opt_v.step(self.v.backward(((v - R) / nb)[:, None]))
                stats.append((float(-np.minimum(unclipped, clipped).mean()), float(((v - R) ** 2).mean()), float(H.mean()),
                              float(np.mean(np.abs(ratio - 1) > clip))))
        return np.array(stats).mean(0)
