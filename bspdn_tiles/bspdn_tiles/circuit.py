"""
circuit.py -- one element list, three outputs: a flat SPICE deck, a hierarchical SPICE deck, and a Python MNA solve.

Netlist holds R, C, current sources (DC + amplitude x a shared waveform) and series R-L-E branches (inductors, ideal
supplies).  Every element carries an `owner` (e.g. "R12_3" for row 12, region 3, or "top").  The hierarchical writer
turns every owner into a .subckt whose ports are exactly the nodes it shares with other owners ("ports wherever the
metal continues to a neighbour"); identical regions share one .subckt definition.  Because flat deck, hierarchical deck
and Python solve are written from the same list, they describe the same circuit by construction.

MNA (Python):   [C 0; 0 -L] x' + [G B; B^T -R] x = [s(t); E]      x = [node voltages; branch currents]
  DC: C open, L short.  Transient: trapezoidal rule with a fixed step, one sparse LU factorization.
  Dense blocks (reduced tile models) can be stamped directly with add_block().
"""
from __future__ import annotations
import os, re, shutil, subprocess, tempfile, time
from collections import OrderedDict
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_OPTS = "set wr_singlescale\nset wr_vecnames\noption numdgt=10\n"


class Netlist:
    def __init__(self, title="netlist"):
        self.title = title
        self.R, self.C, self.I, self.BR = [], [], [], []      # tuples, see add_*
        self.waves = OrderedDict()                             # key -> (t array [s], y array)

    # ---- elements ----------------------------------------------------------------------------------------
    def r(self, name, a, b, val, owner="top"):
        self.R.append((name, a, b, float(val), owner))

    def c(self, name, a, b, val, owner="top"):
        if val > 0:
            self.C.append((name, a, b, float(val), owner))

    def i(self, name, a, b, dc, amp=0.0, wave=None, owner="top"):
        """Current dc + amp * wave(t) flowing from a through the source into b (SPICE convention)."""
        self.I.append((name, a, b, float(dc), float(amp), wave, owner))

    def branch(self, name, a, b, R=0.0, L=0.0, E=0.0, owner="top"):
        """Series branch a -> b with v_a - v_b = R i + L di/dt + E (E: ideal source, b = '0' for a supply)."""
        self.BR.append((name, a, b, float(R), float(L), float(E), owner))

    def merge(self, alias):
        """Rename nodes: alias maps node -> the node it is merged into (an ideal short without a resistor)."""
        def f(n):
            seen = 0
            while n in alias and seen < 100:
                n = alias[n]; seen += 1
            return n
        self.R = [(e[0], f(e[1]), f(e[2])) + tuple(e[3:]) for e in self.R]
        self.C = [(e[0], f(e[1]), f(e[2])) + tuple(e[3:]) for e in self.C]
        self.I = [(e[0], f(e[1]), f(e[2])) + tuple(e[3:]) for e in self.I]
        self.BR = [(e[0], f(e[1]), f(e[2])) + tuple(e[3:]) for e in self.BR]
        return f

    def wave(self, key, t, y):
        self.waves[key] = (np.asarray(t, float), np.asarray(y, float))

    def nodes(self):
        s = set()
        for lst in (self.R, self.C, self.I, self.BR):
            for e in lst:
                s.update(e[1:3])
        s.discard("0")
        return sorted(s)

    def counts(self):
        return dict(R=len(self.R), C=len(self.C), I=len(self.I), branches=len(self.BR), nodes=len(self.nodes()))

    # ---- SPICE ---------------------------------------------------------------------------------------------
    @staticmethod
    def _pwl(t, y):
        return "PWL(" + " ".join(f"{a:.6e} {b:.6e}" for a, b in zip(t, y)) + ")"

    def _lines(self, elems, rename=lambda n: n):
        L = []
        R_, C_, I_, B_ = elems
        for (n, a, b, v, _) in R_:
            L.append(f"R{n} {rename(a)} {rename(b)} {v:.9g}")
        for (n, a, b, v, _) in C_:
            L.append(f"C{n} {rename(a)} {rename(b)} {v:.6e}")
        for (n, a, b, dc, amp, w, _) in I_:
            if dc != 0 or w is None:
                L.append(f"I{n} {rename(a)} {rename(b)} DC {dc:.6e}")
            if w is not None and amp != 0:
                L.append(f"G{n} {rename(a)} {rename(b)} wv_{w} 0 {amp:.6e}")
        for (n, a, b, R, Lv, E, _) in B_:
            nodes = [rename(a)]
            parts = []
            if R:
                parts.append(("R", R))
            if Lv:
                parts.append(("L", Lv))
            parts.append(("V", E))                                    # zero-volt source = ammeter, always present
            for k, (kind, v) in enumerate(parts):
                nxt = rename(b) if k == len(parts) - 1 else f"{rename(a)}_{n}_{k}"
                if kind == "V":
                    L.append(f"V{n} {nodes[-1]} {nxt} DC {v:.9g}")
                else:
                    L.append(f"{kind}{n} {nodes[-1]} {nxt} {v:.9g}")
                nodes.append(nxt)
        return L

    def _wave_sources(self):
        return [f"Vwv_{k} wv_{k} 0 {self._pwl(*w)}" for k, w in self.waves.items()]

    def spice_flat(self):
        L = [f"* {self.title} (flat)"] + self._wave_sources()
        L += self._lines((self.R, self.C, self.I, self.BR))
        return "\n".join(L)

    def spice_hier(self, keep=()):
        """Hierarchical deck.  Returns (text, path) where path(node) gives the SPICE name of a flat node."""
        groups = OrderedDict()
        for kind, lst in enumerate((self.R, self.C, self.I, self.BR)):
            for e in lst:
                groups.setdefault(e[-1], ([], [], [], []))[kind].append(e)
        use = {}
        for o, g in groups.items():
            for lst in g:
                for e in lst:
                    for n in e[1:3]:
                        use.setdefault(n, set()).add(o)
        for k in self.waves:
            use.setdefault(f"wv_{k}", set()).add("__waves__")
        keep = set(keep)
        defs, sigs, inst, path = [], {}, [], {}
        top_elems = groups.pop("top", ([], [], [], []))
        for o, g in groups.items():
            order = []
            for lst in g:
                for e in lst:
                    for n in e[1:3]:
                        if n != "0" and n not in order:
                            order.append(n)
                    if len(e) == 7 and e[5] is not None and f"wv_{e[5]}" not in order:   # current source wave node
                        order.append(f"wv_{e[5]}")
            ports = [n for n in order if n.startswith("wv_") or len(use.get(n, ())) > 1 or n in keep]
            local = {n: (f"p{i}" if n in ports else f"n{i}") for i, n in enumerate(order)}
            # local element names, so that identical regions give identical bodies
            g_loc = tuple([(f"{j}",) + tuple(e[1:]) for j, e in enumerate(lst)] for lst in g)
            body = self._lines(g_loc, rename=lambda n: "0" if n == "0" else local.get(n, n))
            body = [re.sub(r" wv_\w+ 0 ", lambda m: f" {local[m.group(0).split()[0]]} 0 ", l) for l in body]
            sig = (tuple(local[n] for n in ports), tuple(body))
            if sig not in sigs:
                nm = f"REG{len(sigs)}"
                sigs[sig] = nm
                defs.append(f".subckt {nm} " + " ".join(local[n] for n in ports) + "\n" + "\n".join(body) + f"\n.ends {nm}")
            xi = f"X{o}"
            inst.append(f"{xi} " + " ".join(ports) + f" {sigs[sig]}")
            for n in order:
                path[n] = n if n in ports else f"{xi.lower()}.{local[n]}"
        L = [f"* {self.title} (hierarchical: {len(groups)} region instances, {len(sigs)} distinct subcircuits)"]
        L += defs + self._wave_sources() + inst + self._lines(top_elems)
        return "\n".join(L), (lambda n: path.get(n, n)), dict(instances=len(groups), subckts=len(sigs))

    # ---- Python MNA -----------------------------------------------------------------------------------------
    def mna(self):
        return MNA.from_netlist(self)


class MNA:
    """Sparse MNA system.  Nodes are indexed 0..N-1 (ground excluded), branches N..N+B-1."""

    def __init__(self, node_names):
        self.names = list(node_names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.N = len(self.names)
        self._g, self._c = ([], [], []), ([], [], [])
        self.blocksG, self.blocksC = [], []
        self.s_dc = np.zeros(self.N)
        self.s_wave = OrderedDict()                     # wave key -> amplitude vector
        self.waves = OrderedDict()
        self.br = []                                     # (a_idx or -1, b_idx or -1, R, L, E)

    def _stamp(self, store, a, b, v):
        ia, ib = self.idx.get(a, -1), self.idx.get(b, -1)
        r, c, d = store
        for (i, j, s) in ((ia, ia, v), (ib, ib, v), (ia, ib, -v), (ib, ia, -v)):
            if i >= 0 and j >= 0:
                r.append(i); c.append(j); d.append(s)

    def add_g(self, a, b, g):
        self._stamp(self._g, a, b, g)

    def add_c(self, a, b, c):
        self._stamp(self._c, a, b, c)

    def add_block(self, kind, idx, M):
        (self.blocksG if kind == "G" else self.blocksC).append((np.asarray(idx), np.asarray(M)))

    def add_i(self, a, b, dc, amp=0.0, wave=None):
        """dc + amp*wave(t) flowing a -> b through the source: leaves node a, enters node b."""
        ia, ib = self.idx.get(a, -1), self.idx.get(b, -1)
        for i, sgn in ((ia, -1.0), (ib, 1.0)):
            if i < 0:
                continue
            self.s_dc[i] += sgn * dc
            if wave is not None and amp:
                self.s_wave.setdefault(wave, np.zeros(self.N))[i] += sgn * amp

    def add_i_vec(self, vec_dc=None, wave=None, vec_amp=None):
        if vec_dc is not None:
            self.s_dc += vec_dc
        if wave is not None:
            self.s_wave.setdefault(wave, np.zeros(self.N))
            self.s_wave[wave] += vec_amp

    def add_branch(self, a, b, R=0.0, L=0.0, E=0.0):
        self.br.append((self.idx.get(a, -1), self.idx.get(b, -1), R, L, E))

    @classmethod
    def from_netlist(cls, nl: Netlist):
        m = cls(nl.nodes())
        for (_, a, b, v, _) in nl.R:
            m.add_g(a, b, 1.0 / v)
        for (_, a, b, v, _) in nl.C:
            m.add_c(a, b, v)
        for (_, a, b, dc, amp, w, _) in nl.I:
            m.add_i(a, b, dc, amp, w)
        for (_, a, b, R, L, E, _) in nl.BR:
            m.add_branch(a, b, R, L, E)
        m.waves = OrderedDict(nl.waves)
        return m

    # ---- matrices --------------------------------------------------------------------------------------------
    def _assemble(self):
        N, B = self.N, len(self.br)
        def mat(store, blocks):
            r, c, d = (list(x) for x in store)
            for idx, M in blocks:
                ii, jj = np.meshgrid(idx, idx, indexing="ij")
                r += list(ii.ravel()); c += list(jj.ravel()); d += list(M.ravel())
            return sp.coo_matrix((d, (r, c)), shape=(N + B, N + B)).tocsc()
        G = mat(self._g, self.blocksG)
        C = mat(self._c, self.blocksC)
        rows, cols, vals = [], [], []
        Rd, Ld, E = np.zeros(B), np.zeros(B), np.zeros(B)
        for k, (a, b, R, L, e) in enumerate(self.br):
            for i, s in ((a, 1.0), (b, -1.0)):
                if i >= 0:
                    rows += [i, N + k]; cols += [N + k, i]; vals += [s, s]
            Rd[k], Ld[k], E[k] = R, L, e
        Bm = sp.coo_matrix((vals, (rows, cols)), shape=(N + B, N + B)).tocsc()
        K = (G + Bm - sp.diags(np.concatenate([np.zeros(N), Rd]))).tocsc()
        M = (C - sp.diags(np.concatenate([np.zeros(N), Ld]))).tocsc()
        return K, M, E

    def _rhs(self, t, E):
        s = self.s_dc.copy()
        for k, vec in self.s_wave.items():
            tw, yw = self.waves[k]
            s = s + vec * float(np.interp(t, tw, yw, left=yw[0], right=yw[-1]))
        return np.concatenate([s, E])

    def dc(self, t=0.0):
        K, M, E = self._assemble()
        x = spla.spsolve(K, self._rhs(t, E))
        return x[:self.N], x[self.N:]

    def transient(self, t_stop, dt, probes=None, record_every=1, theta=0.5):
        """theta-method from the DC operating point at t = 0: theta = 0.5 trapezoidal (as ngspice), theta = 1 backward
        Euler (no trapezoidal ringing on nodes without capacitance, used for the reduced domain).
        probes: node names (default all).  Returns t, V (len(probes) x steps), branch currents (B x steps)."""
        K, M, E = self._assemble()
        A = (M + theta * dt * K).tocsc()
        Bk = (M - (1 - theta) * dt * K).tocsc()
        lu = spla.splu(A)
        x = spla.spsolve(K, self._rhs(0.0, E))
        n = int(round(t_stop / dt))
        pi = np.arange(self.N) if probes is None else np.array([self.idx[p] for p in probes])
        ts, out, ib = [0.0], [x[pi]], [x[self.N:]]
        f_old = self._rhs(0.0, E)
        for k in range(1, n + 1):
            t = k * dt
            f_new = self._rhs(t, E)
            x = lu.solve(Bk @ x + dt * (theta * f_new + (1 - theta) * f_old))
            f_old = f_new
            if k % record_every == 0:
                ts.append(t); out.append(x[pi]); ib.append(x[self.N:])
        return np.array(ts), np.array(out).T, np.array(ib).T


# ---- ngspice ---------------------------------------------------------------------------------------------------
def run_ngspice(deck, workdir=None, keep=False, timeout=1800):
    """Run a deck whose .control block writes wrdata files.  Returns (dict file -> (header, data), runtime, log)."""
    exe = shutil.which("ngspice")
    if not exe:
        raise RuntimeError("ngspice not found on PATH")
    wd = workdir or tempfile.mkdtemp(prefix="bt_")
    os.makedirs(wd, exist_ok=True)
    with open(os.path.join(wd, "deck.cir"), "w", encoding="utf-8") as f:
        f.write(deck)
    t0 = time.time()
    r = subprocess.run([exe, "-b", "deck.cir"], cwd=wd, capture_output=True, text=True, timeout=timeout)
    dt = time.time() - t0
    res = {}
    for fn in re.findall(r"wrdata\s+(\S+)", deck):
        p = os.path.join(wd, fn)
        if not os.path.exists(p):
            raise RuntimeError(f"ngspice wrote no {fn}.  Log tail:\n{(r.stdout + r.stderr)[-3000:]}")
        with open(p, encoding="utf-8", errors="replace") as f:
            hdr = f.readline().split()
            res[fn] = (hdr, np.loadtxt(f, ndmin=2))
    if not keep and workdir is None:
        shutil.rmtree(wd, ignore_errors=True)
    return res, dt, r.stdout + r.stderr


def spice_probe_deck(body, probes, analysis="op", tran=None, chunk=200):
    """Deck that writes v(probe) for every probe (in chunks of wrdata files).  analysis 'op' or 'tran' (tran=(dt, tstop))."""
    L = [body, ".control", _OPTS.strip()]
    if analysis == "op":
        L.append("op")
    else:
        L.append(f"tran {tran[0]:.4e} {tran[1]:.4e}")
    files = []
    for i in range(0, len(probes), chunk):
        fn = f"p{i // chunk}.txt"
        L.append(f"wrdata {fn} " + " ".join(f"v({p})" for p in probes[i:i + chunk]))
        files.append(fn)
    L += [".endc", ".end"]
    return "\n".join(l for l in L if l != ""), files


def ngspice_probe(body, probes, analysis="op", tran=None):
    """Values of v(probe).  op -> array (n_probes,).  tran -> (t, array n_probes x steps)."""
    deck, files = spice_probe_deck(body, probes, analysis, tran)
    res, dt, log = run_ngspice(deck)
    cols, t = [], None
    for fn in files:
        hdr, d = res[fn]
        t = d[:, 0]
        cols.append(d[:, 1:])
    D = np.concatenate(cols, axis=1)
    if analysis == "op":
        return D[0], dt
    return (t, D.T), dt
