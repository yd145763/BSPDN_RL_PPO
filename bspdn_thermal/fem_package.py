"""Step 3a - whole-package FEM (scikit-fem, Hex1), lidded and lidless, heat sink on top, board below.

Boundary conditions:  top of the heat-sink base: h = 1 / (R_ca * A_base) to T_amb (R_ca = 0.3 K/W [LF][LC]).
                      bottom of the substrate: h = 10 W/m2K [L]   or   h = 1 / (R_ext * A_sub), R_ext = 20 K/W [P].
                      all other faces adiabatic.  The cavity under the lid is air (k 0.026).
Power: per tile and per layer from power.py (out/power_layers.npz).
"""
import os, json, time
import numpy as np
from femcore import TensorFEM, lines, UM
import stack as st

HERE = os.path.dirname(os.path.abspath(__file__))
NT = 10
TILE = 100.8


def load_power(scale=None):
    d = np.load(os.path.join(HERE, "out", "power_layers.npz"))
    P = {k: d[k].copy() for k in d.files}
    return P


def layer_sources(P, mult=None):
    """(n, n) W per tile for each heat-source layer role.  mult: dict role -> (n, n) multipliers (electro-thermal)."""
    src = dict(feol=P["cells"] + P["vbpr"] + P["rail"], tsi=P["ntsv"], bsm=P["bsm"] + P["via_bsm_grid"] + P["grid"],
               ubump=P["bump_tile"], substrate=np.full((NT, NT), float(P["loss_pkg"]) / NT ** 2))
    return src


class Package:
    def __init__(self, variant="lidded", board="h10", beol="itf", per_tile=3):
        self.variant, self.board = variant, board
        self.L = st.build(variant, beol)
        D, I, S, G, K = st.DIE_HALF, st.INT_HALF, st.SUB_HALF, st.LEG_IN, st.SINK_HALF
        die = list(np.arange(NT + 1) * TILE - D)
        right = [560, 650, 780, I, 1200, 1400, G, 1800, S, 2300, 2600, K]
        bx = sorted([-v for v in right] + die + right)
        self.x = lines(np.array(bx), [per_tile if (a >= -D - 1e-6 and b <= D + 1e-6) else 1 for a, b in zip(bx[:-1], bx[1:])])
        zb = [0.0] + [l["z1"] for l in self.L]
        self.z = lines(np.array(zb), [l["n"] for l in self.L])
        self.fem = TensorFEM(self.x, self.x, self.z)
        f = self.fem
        self.lay = np.searchsorted(np.array([l["z1"] for l in self.L]), f.zc)        # layer index of every element
        kz = np.zeros(f.nel); kxy = np.zeros(f.nel)
        inside = np.zeros(f.nel, bool)
        for i, l in enumerate(self.L):
            m = self.lay == i
            ins = m & (np.abs(f.xc) <= l["half"]) & (np.abs(f.yc) <= l["half"])
            kz[ins] = l["kz"]; kxy[ins] = l["kxy"]; inside |= ins
            out = m & ~ins
            kz[out] = st.K_AIR; kxy[out] = st.K_AIR
        if variant == "lidded":
            zl0 = next(l for l in self.L if l["name"] == "Cu lid")["z0"]
            z_c4 = next(l for l in self.L if l["name"].startswith("C4"))
            leg = st.lid_leg(f.xc, f.yc) & (f.zc > z_c4["z0"]) & (f.zc < zl0) & ~inside
            kz[leg] = 400; kxy[leg] = 400
            adh = leg & (f.zc < z_c4["z1"])
            kz[adh] = st.K_ADH; kxy[adh] = st.K_ADH
        self.kz, self.kxy = kz, kxy
        f.assemble(kxy, kz)
        ztop = self.z[-1]
        A_sink = (2 * st.SINK_HALF * UM) ** 2
        self.h_top = 1.0 / (st.R_CA * A_sink)
        self.i_top = f.add_robin(f.facets_where(lambda x, y, z: np.isclose(z, ztop)), self.h_top, st.T_AMB)
        A_sub = (2 * st.SUB_HALF * UM) ** 2
        self.h_bot = st.H_BOARD if board == "h10" else 1.0 / (st.R_EXT * A_sub)
        self.i_bot = f.add_robin(f.facets_where(lambda x, y, z: np.isclose(z, 0.0) & (np.abs(x) <= st.SUB_HALF + 1e-6) & (np.abs(y) <= st.SUB_HALF + 1e-6)),
                                 self.h_bot, st.T_AMB)
        f.factor()
        # tile index of each element (inside the die footprint)
        self.ti = np.floor((f.yc + D) / TILE).astype(int)          # row i <-> y
        self.tj = np.floor((f.xc + D) / TILE).astype(int)          # column j <-> x
        self.in_die = (np.abs(f.xc) < D) & (np.abs(f.yc) < D)

    def role_layer(self, role):
        return next(i for i, l in enumerate(self.L) if l.get("role") == role)

    def q_field(self, src):
        """Volumetric source per element from per-tile powers per role."""
        f = self.fem
        q = np.zeros(f.nel)
        for role, Pt in src.items():
            li = self.role_layer(role)
            m = self.lay == li
            if role == "substrate":                                    # package-plane loss: under the die footprint
                m = m & self.in_die
            else:
                m = m & self.in_die
            vol_tile = np.zeros((NT, NT))
            np.add.at(vol_tile, (self.ti[m], self.tj[m]), f.vol[m])
            q[m] = Pt[self.ti[m], self.tj[m]] / vol_tile[self.ti[m], self.tj[m]]
        return q

    def solve(self, src):
        f = self.fem
        q = self.q_field(src)
        self.P_in = float((q * f.vol).sum())
        rhs = f.load(q)
        T = f.solve(rhs)
        self.T = T
        up = f.robin_flux(T, self.i_top); down = f.robin_flux(T, self.i_bot)
        return T, dict(P_in_W=self.P_in, Q_up_W=up, Q_down_W=down, energy_balance_W=self.P_in - up - down)

    def tile_T(self, T, role="feol", stat="mean"):
        f = self.fem
        li = self.role_layer(role)
        m = (self.lay == li) & self.in_die
        Te = T[f.mesh.t[:, m]].mean(axis=0)
        out = np.zeros((NT, NT)); w = np.zeros((NT, NT))
        if stat == "mean":
            np.add.at(out, (self.ti[m], self.tj[m]), Te * f.vol[m]); np.add.at(w, (self.ti[m], self.tj[m]), f.vol[m])
            return out / w
        out[:] = -np.inf
        np.maximum.at(out, (self.ti[m], self.tj[m]), Te)
        return out

    def layer_profile(self, T, xq, yq):
        """Mean T of every layer along the vertical line through (xq, yq) and the nodal T(z) on that line."""
        G = self.fem.grid(T)
        ix = np.argmin(np.abs(self.x - xq)); iy = np.argmin(np.abs(self.x - yq))
        col = G[ix, iy, :]
        prof = []
        for l in self.L:
            m = (self.z >= l["z0"] - 1e-9) & (self.z <= l["z1"] + 1e-9)
            prof.append(dict(name=l["name"], T_bot=float(col[m][0]), T_top=float(col[m][-1])))
        return col, prof


def run_case(variant, board, P, beol="itf"):
    t0 = time.time()
    pk = Package(variant, board, beol)
    src = layer_sources(P)
    T, bal = pk.solve(src)
    Tt = pk.tile_T(T, "feol")
    i, j = np.unravel_index(np.argmax(Tt), Tt.shape)
    xh, yh = (j + 0.5) * TILE - st.DIE_HALF, (i + 0.5) * TILE - st.DIE_HALF
    col, prof = pk.layer_profile(T, xh, yh)
    res = dict(variant=variant, board=board, beol=beol, nodes=int(len(T)), elements=int(pk.fem.nel), **bal,
               up_fraction=bal["Q_up_W"] / bal["P_in_W"],
               T_feol_max_C=float(T[pk.fem.mesh.t[:, (pk.lay == pk.role_layer("feol"))]].max()),
               T_feol_mean_C=float(np.average(Tt)), T_feol_min_tile_C=float(Tt.min()), hottest_tile=[int(i), int(j)],
               T_sink_top_mean_C=float(pk.fem.grid(T)[:, :, -1].mean()),
               h_top=pk.h_top, h_bottom=pk.h_bot, profile_hot_tile=prof, runtime_s=time.time() - t0)
    return pk, T, Tt, res


if __name__ == "__main__":
    P = load_power()
    for v in ("lidded", "lidless"):
        for b in ("h10", "rext20"):
            pk, T, Tt, r = run_case(v, b, P)
            print(v, b, {k: r[k] for k in ("nodes", "P_in_W", "Q_up_W", "Q_down_W", "energy_balance_W", "T_feol_max_C", "T_feol_mean_C", "runtime_s")})


def layer_flux(pk, T, name, where=None):
    """Upward heat flow (W) through layer `name`, from element-averaged gradients (exact for trilinear elements),
    summed over the elements of its middle sub-layer (optionally only where where(xc, yc) is True)."""
    f = pk.fem
    G = f.grid(T)
    li = next(i for i, l in enumerate(pk.L) if l["name"] == name)
    ks = np.where((pk.z[:-1] >= pk.L[li]["z0"] - 1e-9) & (pk.z[1:] <= pk.L[li]["z1"] + 1e-9))[0]
    k = ks[len(ks) // 2]
    dz = (pk.z[k + 1] - pk.z[k]) * UM
    face = lambda kk: 0.25 * (G[:-1, :-1, kk] + G[1:, :-1, kk] + G[:-1, 1:, kk] + G[1:, 1:, kk])
    dT = face(k) - face(k + 1)
    xc = 0.5 * (pk.x[1:] + pk.x[:-1])
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    area = np.outer(np.diff(pk.x), np.diff(pk.x)) * UM ** 2
    # kz of the elements in this sub-layer
    m = pk.fem.ke == k
    KZ = np.zeros_like(area); KZ[pk.fem.ie[m], pk.fem.je[m]] = pk.kz[m]
    q = KZ * dT / dz * area
    if where is not None:
        q = q * where(X, Y)
    return float(q.sum())
