"""
evaluate.py -- score a template assignment (one template index per tile) and the baseline assignments.

Per assignment:
  static drop   worst cell of every tile (monitor cells) and the domain-wide worst / mean
  dynamic drop  optional (transient on the domain): worst drop and swing per tile
  fit           N_req = P_tile / P_cell(alpha_nominal);  utilization = N_req / N_fit(template);  must stay <= max_utilization
  cost          w_tsv * sum(nTSV x slit-size weight) + w_koz * KOZ-blocked area
                + penalty_drop * sum over tiles max(0, drop / budget - 1) + penalty_fit * sum max(0, util / u_max - 1)
The objective (as agreed): the fewest / cheapest nTSVs such that every tile meets the IR-drop budget and fits its cells.
"""
from __future__ import annotations
import time
import numpy as np
from .domain import Domain


class Evaluator:
    def __init__(self, cfg, pdk, der, tmpls, models, power):
        self.cfg, self.pdk, self.der, self.tmpls, self.models = cfg, pdk, der, tmpls, models
        self.P = np.asarray(power, float)
        self.n = self.P.shape[0]
        f = cfg.activity.clock_ghz * 1e9
        self.n_req = self.P / pdk.p_cell(cfg.activity.alpha_nominal, f)
        self.n_fit = np.array([m.n_cells for m in models])
        self.ntsv = np.array([m.extract["ntsv"] for m in models])
        self.koz_area = np.array([m.extract["koz_blocked_area_um2"] for m in models])
        self.tsv_w = np.array([t.cost_weight for t in tmpls])
        # intrinsic strength: worst intra-tile drop (ports held ideal) per W of tile power
        self.k_intra = np.array([(-m.mv0).max() / m.n_cells / pdk.vdd for m in models])
        self.calls = 0

    def evaluate(self, A, dynamic=False, keep_result=False):
        self.calls += 1
        A = np.asarray(A, int)
        C = self.cfg.constraints
        K = self.cfg.cost
        t0 = time.time()
        dom = Domain(self.cfg, self.der, self.models, A, self.P)
        res = dom.static()
        util = self.n_req / self.n_fit[A]
        drop = res.static_worst
        budget = C.ir_budget_static_mV
        v_drop = np.maximum(0, drop / budget - 1)
        if dynamic:
            res = dom.dynamic(self.pdk, res)
            v_drop = np.maximum(v_drop, np.maximum(0, res.dyn_worst / C.ir_budget_dynamic_mV - 1))
        v_fit = np.maximum(0, util / C.max_utilization - 1)
        tsv = (self.ntsv[A] * self.tsv_w[A]).sum()
        cost = K.w_tsv * tsv + K.w_koz_um2 * self.koz_area[A].sum() + K.penalty_drop * v_drop.sum() + K.penalty_fit * v_fit.sum()
        out = dict(cost=float(cost), feasible=bool((v_drop == 0).all() and (v_fit == 0).all()),
                   worst_static_mV=float(drop.max()), mean_static_mV=float(res.static_mean.mean()),
                   ntsv=float(self.ntsv[A].sum()), tsv_cost=float(tsv), koz_area_um2=float(self.koz_area[A].sum()),
                   drop_violations=int((v_drop > 0).sum()), fit_violations=int((v_fit > 0).sum()),
                   max_util=float(util.max()), cells_fit=int(self.n_fit[A].sum()), cells_req=float(self.n_req.sum()),
                   static_worst=drop, static_mean=res.static_mean, util=util, v_drop=v_drop, v_fit=v_fit,
                   runtime_s=time.time() - t0)
        if dynamic:
            out.update(worst_dynamic_mV=float(res.dyn_worst.max()), worst_swing_mV=float(res.dyn_swing.max()),
                       dyn_worst=res.dyn_worst, dyn_swing=res.dyn_swing)
        if keep_result:
            out["result"], out["domain"] = res, dom
        return out


# ---------------------------------------------------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------------------------------------------------
def uniform(ev, a):
    return np.full((ev.n, ev.n), a, int)


def greedy_hot(ev, quantiles=(0.5, 0.8), choice=None):
    """Dense where the map is hot: the hottest 20 % of tiles get the densest pitch, the next 30 % the medium pitch, the
    rest the sparsest.  The slit is the smallest one (more cells)."""
    pitches = sorted({t.pitch for t in ev.tmpls})
    a_small = min(t.area for t in ev.tmpls)
    pick = choice or {p: next(t.idx for t in ev.tmpls if t.pitch == p and abs(t.area - a_small) < 1e-12) for p in pitches}
    q = np.quantile(ev.P, quantiles)
    A = np.full((ev.n, ev.n), pick[pitches[-1]], int)
    A[ev.P >= q[0]] = pick[pitches[1]] if len(pitches) > 2 else pick[pitches[0]]
    A[ev.P >= q[1]] = pick[pitches[0]]
    return A


def _order(ev):
    """Templates from cheapest to most expensive (per tile)."""
    return list(np.argsort(ev.ntsv * ev.tsv_w * ev.cfg.cost.w_tsv + ev.koz_area * ev.cfg.cost.w_koz_um2, kind="stable"))


def greedy_repair(ev, start=None, max_iter=60, verbose=False, dynamic=False, prune=None):
    """Start cheap; while a tile violates the drop budget, move it to the next more expensive template that lowers its
    drop without breaking its cell fit (all violating tiles per iteration); then try to step every tile back down while
    the whole domain stays feasible (pruning).  dynamic=True also enforces the dynamic budget (one transient per
    iteration, ~2-3 s each; pruning is then off by default).  Returns (assignment, history)."""
    prune = (not dynamic) if prune is None else prune
    order = _order(ev)
    rank = {a: i for i, a in enumerate(order)}
    A = uniform(ev, order[0]) if start is None else np.array(start, int)
    hist = []
    umax = ev.cfg.constraints.max_utilization
    for it in range(max_iter):
        m = ev.evaluate(A, dynamic=dynamic)
        hist.append((A.copy(), m["cost"], m["worst_static_mV"], m["feasible"]))
        bad = np.argwhere(m["v_drop"] > 0)
        if len(bad) == 0:
            break
        moved = False
        for (i, j) in bad:
            # cheapest template that is intrinsically stronger (lower intra-tile drop per W) and still fits the cells
            cand = [a for a in order if ev.k_intra[a] < ev.k_intra[A[i, j]] - 1e-12 and ev.n_req[i, j] / ev.n_fit[a] <= umax]
            if cand:
                A[i, j] = cand[0]; moved = True
        if verbose:
            print(f"repair it {it}: cost {m['cost']:.0f}, worst {m['worst_static_mV']:.2f} mV, violations {len(bad)}")
        if not moved:
            break
    # pruning: try cheaper templates tile by tile (most expensive first)
    m = ev.evaluate(A, dynamic=dynamic)
    if m["feasible"] and prune:
        for (i, j) in sorted(np.ndindex(ev.n, ev.n), key=lambda ij: -rank[A[ij]]):
            for a in order[:rank[A[i, j]]]:
                B = A.copy(); B[i, j] = a
                mb = ev.evaluate(B, dynamic=dynamic)
                if mb["feasible"] and mb["cost"] < m["cost"]:
                    A, m = B, mb
                    break
        hist.append((A.copy(), m["cost"], m["worst_static_mV"], m["feasible"]))
    return A, hist


def baselines(ev, dynamic=False):
    """All uniform assignments, greedy-hot and greedy-repair, scored.  Returns dict name -> (A, metrics)."""
    out = {}
    for t in ev.tmpls:
        A = uniform(ev, t.idx)
        out[f"all {t.name}"] = (A, ev.evaluate(A, dynamic=dynamic))
    A = greedy_hot(ev)
    out["greedy hot"] = (A, ev.evaluate(A, dynamic=dynamic))
    A, _ = greedy_repair(ev)
    out["greedy repair"] = (A, ev.evaluate(A, dynamic=dynamic))
    return out
