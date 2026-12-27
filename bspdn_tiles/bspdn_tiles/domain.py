"""
domain.py -- n x n tiles, each with its template, joined through the global backside grid, fed from the package.

Nodes of the domain = the tile ports only:  the ends of the global grid straps (a port on a tile edge is the same node
for the two tiles that share the edge: matched by global coordinates and net) and the bumps.  Each tile contributes
its reduced conductance block G_red (per net) and its Norton load J * I_cell.  Bumps connect through R_bump + L_bump to
a package node per net, which reaches the ideal supply through R_pkg + L_pkg.

Static:  one sparse solve -> port voltages -> drop at the monitor cells (and, on request, at every cell) of every tile.
Dynamic: the tile capacitance C_tile is stamped as a rank-1 block C_tile * u u^T, u = [w_vdd; -w_vss], w = the share of
         the load current each port delivers (J / sum J); the load is J * I_cell(t).  Trapezoidal transient on the domain;
         the cell voltages follow quasi-statically from the port voltages (intra-tile RC time constants are a few ps,
         far below the package resonance; the fast per-cell ripple is therefore not resolved, see the validation).
"""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
from .circuit import MNA
from .geometry import NETS
from .powermap import scenario_waves, hot_mask


def _key(x):
    return round(float(x), 5)


@dataclass
class DomainResult:
    static_worst: np.ndarray        # (n, n) mV, worst monitor cell per tile
    static_mean: np.ndarray         # (n, n) mV
    vp: list                        # per tile: {net: port voltages}
    i_cell: np.ndarray              # (n, n) A per cell
    runtime: float
    dyn_worst: np.ndarray = None    # (n, n) mV
    dyn_swing: np.ndarray = None    # (n, n) mV
    t: np.ndarray = None
    v_hub: np.ndarray = None        # (n, n, steps) worst monitor cell voltage over time
    i_supply: np.ndarray = None


class Domain:
    def __init__(self, cfg, der, models, assignment, power):
        """models: list of TileModel indexed by template idx; assignment: (n, n) int; power: (n, n) W per tile."""
        self.cfg, self.der, self.models = cfg, der, models
        self.A = np.asarray(assignment, int)
        self.P = np.asarray(power, float)
        self.n = self.A.shape[0]
        self._build_index()

    def _build_index(self):
        n, T = self.n, self.der.tile_um
        names, idx = {}, {}
        self.tile_idx = {}
        bumps = []
        for i in range(n):
            for j in range(n):
                m = self.models[self.A[i, j]]
                d = {}
                for net in NETS:
                    ids = []
                    for (nm, x, y) in m.ports[net]:
                        gx, gy = j * T + x, i * T + y
                        key = (net, "bump", i, j, nm) if nm.startswith("BUMP") else (net, _key(gx), _key(gy))
                        if key not in idx:
                            idx[key] = len(idx); names[idx[key]] = f"n{idx[key]}"
                            if nm.startswith("BUMP"):
                                bumps.append((idx[key], net))
                        ids.append(idx[key])
                    d[net] = np.array(ids)
                self.tile_idx[(i, j)] = d
        self.n_nodes = len(idx)
        self.node_names = [names[k] for k in range(self.n_nodes)] + ["pkg_vdd", "pkg_vss"] + \
            (["pkg_cm"] if self.cfg.package.c_pkg > 0 else [])
        self.bumps = bumps

    def i_cell(self):
        vdd = self.cfg.pdk.vdd
        nc = np.array([[self.models[a].n_cells for a in row] for row in self.A])
        return self.P / vdd / nc

    def _mna(self, with_caps=False):
        cfg = self.cfg
        m = MNA(self.node_names)
        for (i, j), d in self.tile_idx.items():
            tm = self.models[self.A[i, j]]
            for net in NETS:
                m.add_block("G", d[net], tm.G[net])
            if with_caps:
                wv = tm.J["vdd"] / tm.J["vdd"].sum()
                ws = tm.J["vss"] / tm.J["vss"].sum()
                u = np.concatenate([wv, -ws])
                m.add_block("C", np.concatenate([d["vdd"], d["vss"]]), tm.c_tile * np.outer(u, u))
        P = cfg.package
        for (k, net) in self.bumps:
            m.add_branch(self.node_names[k], f"pkg_{net}", P.r_bump, P.l_bump)
        m.add_branch("pkg_vdd", "0", P.r_pkg, P.l_pkg, cfg.pdk.vdd)
        m.add_branch("pkg_vss", "0", P.r_pkg, P.l_pkg, 0.0)
        if P.c_pkg > 0 and with_caps:
            m.add_g("pkg_vdd", "pkg_cm", 1.0 / P.r_c_pkg)
            m.add_c("pkg_cm", "pkg_vss", P.c_pkg)
        elif P.c_pkg > 0:
            m.add_g("pkg_vdd", "pkg_cm", 1.0 / P.r_c_pkg)
        return m

    def _load_vectors(self, ic):
        """Port injection per tile for the given per-cell currents (n, n)."""
        s = np.zeros(len(self.node_names))
        for (i, j), d in self.tile_idx.items():
            tm = self.models[self.A[i, j]]
            for net in NETS:
                np.add.at(s, d[net], tm.J[net] * ic[i, j])
        return s

    # ---------------------------------------------------------------------------------------------------------
    def static(self):
        t0 = time.time()
        ic = self.i_cell()
        m = self._mna()
        m.add_i_vec(self._load_vectors(ic))
        v, _ = m.dc()
        vdd = self.cfg.pdk.vdd
        worst = np.zeros((self.n, self.n)); mean = np.zeros((self.n, self.n)); vps = {}
        for (i, j), d in self.tile_idx.items():
            tm = self.models[self.A[i, j]]
            vp = {net: v[d[net]] for net in NETS}
            vm = tm.monitor_voltages(vp, ic[i, j])
            worst[i, j] = (vdd - vm.min()) * 1e3
            mean[i, j] = (vdd - vm.mean()) * 1e3
            vps[(i, j)] = vp
        return DomainResult(worst, mean, vps, ic, time.time() - t0)

    def cell_map(self, res, i, j):
        """Static drop (mV) of every cell of tile (i, j) -> (rows, slots) array (NaN where the KOZ removed the cell)."""
        tm = self.models[self.A[i, j]]
        v = tm.cell_voltages(res.vp[(i, j)], res.i_cell[i, j])
        out = np.full((self.der.n_rows, self.der.n_slots), np.nan)
        out[tm.cell_rk[:, 0], tm.cell_rk[:, 1]] = (self.cfg.pdk.vdd - v) * 1e3
        return out

    def dynamic(self, pdk, res_static=None, t_stop=None, dt=None, top_k=None, theta=1.0):
        """Transient with the scenario waveforms (powermap.scenario_waves).  Adds dyn_worst / dyn_swing to the result."""
        cfg = self.cfg
        t_stop = t_stop or cfg.sim.t_stop_ns * 1e-9
        dt = dt or cfg.sim.dt_ps * 1e-12
        top_k = top_k or cfg.sim.dynamic_top_k
        res = res_static or self.static()
        t0 = time.time()
        ic = res.i_cell
        hot = hot_mask(cfg, self.P)
        m = self._mna(with_caps=True)
        tt = np.arange(0, t_stop + dt / 2, dt)
        W = scenario_waves(cfg, pdk, tt)
        m.waves = {k: (tt, v) for k, v in W.items()}
        ic_run = np.where(hot, 0.0, ic); ic_step = np.where(hot, ic, 0.0)
        m.add_i_vec(None, "run", self._load_vectors(ic_run))
        m.add_i_vec(None, "step", self._load_vectors(ic_step))
        t, V, ib = m.transient(t_stop, dt, theta=theta)
        vdd = cfg.pdk.vdd
        worst = np.zeros((self.n, self.n)); swing = np.zeros((self.n, self.n))
        vh = np.zeros((self.n, self.n, len(t)))
        for (i, j), d in self.tile_idx.items():
            tm = self.models[self.A[i, j]]
            wave = W["step"] if hot[i, j] else W["run"]
            icw = ic[i, j] * wave
            vs = tm.monitor_voltages(res.vp[(i, j)], ic[i, j])
            sel = np.argsort(vs)[:top_k]
            vm = tm.Mv["vdd"][sel] @ V[d["vdd"]] - tm.Mv["vss"][sel] @ V[d["vss"]] + np.multiply.outer(tm.mv0[sel], icw)
            worst[i, j] = (vdd - vm.min()) * 1e3
            late = t >= cfg.power_map.t_step_ns * 1e-9
            swing[i, j] = (vm[:, late].max(1) - vm[:, late].min(1)).max() * 1e3
            vh[i, j] = vm.min(0)
        res.dyn_worst, res.dyn_swing, res.t, res.v_hub = worst, swing, t, vh
        res.i_supply = -ib[-2]
        res.runtime_dyn = time.time() - t0
        return res
