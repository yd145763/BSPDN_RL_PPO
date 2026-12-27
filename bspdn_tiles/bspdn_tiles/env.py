"""
env.py -- gym-style environment around the Evaluator, for the RL step that comes later.

TemplateEnv(mode="sequential")   one episode = n x n steps; step k assigns a template to tile k (raster order).
                                 Reward 0 until the last step, then -cost / cost_scale (sparse, final reward).
TemplateEnv(mode="edit")         start from an assignment (default: greedy-hot); each step changes one tile
                                 (action = tile * n_templates + template); reward = (old cost - new cost) / cost_scale;
                                 episode ends after max_steps.
Observation (flat float32 vector): per tile [power / max power, one-hot of the assigned template (zeros = unassigned),
cursor flag (sequential) or normalized static drop (edit)].
Works with gymnasium if it is installed (spaces + Env base class), otherwise with a minimal stand-in of the same API.
Every step of "edit" mode, and the final step of "sequential", costs one static domain solve (~10-50 ms at 10 x 10).
"""
from __future__ import annotations
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except Exception:                                   # noqa: BLE001
    gym, spaces = None, None

    class _Base:                                    # minimal stand-in
        metadata = {}

        def reset(self, seed=None, options=None):
            self.np_random = np.random.default_rng(seed)


class TemplateEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, evaluator, mode="sequential", start=None, max_steps=200, cost_scale=None):
        self.ev = evaluator
        self.n = evaluator.n
        self.k = len(evaluator.tmpls)
        self.mode = mode
        self.start = start
        self.max_steps = max_steps
        self.cost_scale = cost_scale or float(evaluator.ntsv.max() * self.n * self.n)
        per_tile = 1 + self.k + 1
        if spaces is not None:
            self.observation_space = spaces.Box(0.0, np.inf, shape=(self.n * self.n * per_tile,), dtype=np.float32)
            self.action_space = spaces.Discrete(self.k if mode == "sequential" else self.n * self.n * self.k)
        self.P = evaluator.P / evaluator.P.max()

    # ---------------------------------------------------------------------------------------------------------
    def _obs(self):
        oh = np.zeros((self.n, self.n, self.k), np.float32)
        a = self.A.ravel()
        ok = a >= 0
        oh.reshape(-1, self.k)[np.where(ok)[0], a[ok]] = 1.0
        if self.mode == "sequential":
            extra = np.zeros((self.n, self.n), np.float32)
            if self.pos < self.n * self.n:
                extra.ravel()[self.pos] = 1.0
        else:
            extra = (self.last["static_worst"] / self.ev.cfg.constraints.ir_budget_static_mV).astype(np.float32)
        return np.concatenate([self.P[..., None], oh, extra[..., None]], axis=-1).ravel().astype(np.float32)

    def reset(self, seed=None, options=None):
        if spaces is not None:
            super().reset(seed=seed)
        else:
            _Base.reset(self, seed)
        self.t = 0
        if self.mode == "sequential":
            self.A = np.full((self.n, self.n), -1, int)
            self.pos = 0
            self.last = None
        else:
            from .evaluate import greedy_hot
            self.A = np.array(self.start if self.start is not None else greedy_hot(self.ev), int)
            self.last = self.ev.evaluate(self.A)
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        info = {}
        if self.mode == "sequential":
            self.A.ravel()[self.pos] = int(action)
            self.pos += 1
            done = self.pos >= self.n * self.n
            reward = 0.0
            if done:
                self.last = self.ev.evaluate(self.A)
                reward = -self.last["cost"] / self.cost_scale
                info = {k: v for k, v in self.last.items() if not isinstance(v, np.ndarray)}
            return self._obs(), reward, done, False, info
        tile, tmpl = divmod(int(action), self.k)
        i, j = divmod(tile, self.n)
        old = self.last["cost"]
        self.A[i, j] = tmpl
        self.last = self.ev.evaluate(self.A)
        reward = (old - self.last["cost"]) / self.cost_scale
        trunc = self.t >= self.max_steps
        info = {k: v for k, v in self.last.items() if not isinstance(v, np.ndarray)}
        return self._obs(), reward, False, trunc, info


def random_rollouts(env, n_episodes=5, seed=0):
    """Sanity check of the environment API with a random policy.  Returns the list of final infos."""
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n_episodes):
        obs, _ = env.reset(seed=seed + e)
        done = trunc = False
        info, R = {}, 0.0
        while not (done or trunc):
            a = int(rng.integers(env.k if env.mode == "sequential" else env.n * env.n * env.k))
            obs, r, done, trunc, info = env.step(a)
            R += r
        out.append(dict(ret=R, **{k: info.get(k) for k in ("cost", "feasible", "worst_static_mV", "ntsv")}))
    return out
