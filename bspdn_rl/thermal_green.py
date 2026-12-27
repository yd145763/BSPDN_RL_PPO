"""thermal_green.py -- fast per-tile thermal model for the RL: a Green's (influence) matrix from the package FEM.

The package FEM of bspdn_coupled (constant k, Robin boundaries) is linear, so the FEOL tile temperatures are
    T_tile = T_amb + G @ P_tile          (G in K/W, 100 x 100 for the 10 x 10 tiles)
for any power map.  G is built once per package from unit-power FEM solves (1 W in the FEOL layer of one tile).
The package is symmetric under the 8 rotations / mirrors of the square, so only the 15 tiles of one eighth of the die
are solved; the other columns follow by symmetry (checked with one extra solve, `check=True`).

The nTSV template changes the keff of the thinned Si and the BSM, but in this package almost all heat goes up (> 99 %),
so densest vs sparsest template moves the tile temperatures by < 0.01 K (bspdn_coupled levers_K).  G is therefore built
with the reference keff and the RL uses it for every design; the final design is re-checked with the full FEM loop.

    python thermal_green.py lidded h10      (about 5 min, 3 GB)
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bspdn_coupled"))
OUT = os.path.join(HERE, "out")
N = 10


def _d4(i, j, n=N):
    """The 8 images of tile (i, j) under the symmetries of the square, as (op, i', j')."""
    m = n - 1
    return [(i, j), (j, i), (m - i, j), (i, m - j), (m - i, m - j), (m - j, m - i), (j, m - i), (m - j, i)]


def _apply(T, op, n=N):
    """Image of a temperature map under symmetry op (index into _d4 ordering, acting on the map)."""
    m = n - 1
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    maps = [(I, J), (J, I), (m - I, J), (I, m - J), (m - I, m - J), (m - J, m - I), (J, m - I), (m - J, I)]
    out = np.empty_like(T)
    a, b = maps[op]
    out[a, b] = T
    return out


def build(variant="lidded", board="h10", check=True, verbose=True):
    import coupled as cp
    t0 = time.time()
    pk = cp.fem(variant, board)
    if verbose:
        print(f"{variant} {board}: FEM set-up {time.time() - t0:.0f} s", flush=True)
    G = np.full((N * N, N * N), np.nan)
    z = np.zeros((N, N))
    base = [(i, j) for i in range(N // 2) for j in range(i, N // 2)]          # 15 tiles of one eighth
    for (i, j) in base:
        src = {r: z.copy() for r in cp.ROLES}
        src["feol"][i, j] = 1.0
        t1 = time.time()
        T = pk.solve(src, tol=1e-9)["Tl"]["feol"] - cp.st.T_AMB
        for op, (a, b) in enumerate(_d4(i, j)):
            G[:, a * N + b] = _apply(T, op).ravel()
        if verbose:
            print(f"  tile ({i},{j}): {time.time() - t1:.0f} s, self {T[i, j]:.2f} K/W", flush=True)
    assert not np.isnan(G).any()
    err = None
    if check:
        src = {r: z.copy() for r in cp.ROLES}
        src["feol"][7, 2] = 1.0
        T = pk.solve(src, tol=1e-9)["Tl"]["feol"] - cp.st.T_AMB
        err = float(np.abs(T.ravel() - G[:, 72]).max())
        if verbose:
            print(f"  symmetry check, tile (7,2): max error {err:.2e} K/W", flush=True)
    np.savez(os.path.join(OUT, f"green_{variant}_{board}.npz"), G=G, sym_err=err if err is not None else np.nan,
             T_amb=cp.st.T_AMB)
    return G


def load(variant="lidded", board="h10"):
    p = os.path.join(OUT, f"green_{variant}_{board}.npz")
    if not os.path.exists(p):
        build(variant, board)
    return np.load(p)["G"]


if __name__ == "__main__":
    build(*(sys.argv[1:3] if len(sys.argv) > 2 else ("lidded", "h10")))
