"""Small steady-state heat-conduction FEM on tensor-product hexahedral meshes (scikit-fem, trilinear Hex1 elements).

    div(K grad T) + q = 0,   K = diag(kxy, kxy, kz) per element
    boundary: Robin  -K dT/dn = h (T - T_inf)   on chosen facets, Dirichlet T = g on chosen nodes, adiabatic elsewhere.
Lengths in um inside the mesh; conductivities in W/mK, sources in W/m3, h in W/m2K are converted here (1 um = 1e-6 m).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import skfem
from skfem import MeshHex, Basis, FacetBasis, ElementHex1, ElementHex0, BilinearForm, LinearForm, asm, condense
from skfem.helpers import dot

UM = 1e-6


@BilinearForm
def _cond(u, v, w):
    return w.kxy * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) + w.kz * u.grad[2] * v.grad[2]


@LinearForm
def _src(v, w):
    return w.q * v


@BilinearForm
def _robin_a(u, v, w):
    return w.h * u * v


@LinearForm
def _robin_b(v, w):
    return w.h * w.tinf * v


class TensorFEM:
    def __init__(self, x, y, z):
        """x, y, z: node coordinates (um), increasing."""
        self.x, self.y, self.z = (np.asarray(a, float) for a in (x, y, z))
        self.mesh = MeshHex.init_tensor(self.x * UM, self.y * UM, self.z * UM)
        self.basis = Basis(self.mesh, ElementHex1())
        self.b0 = self.basis.with_element(ElementHex0())
        c = self.mesh.p[:, self.mesh.t].mean(axis=1) / UM               # element centres (um)
        self.xc, self.yc, self.zc = c
        self.nel = self.mesh.t.shape[1]
        # element (i, j, k) index along each axis, so that fields can be filled per layer / per tile
        self.ie = np.searchsorted(self.x, self.xc) - 1
        self.je = np.searchsorted(self.y, self.yc) - 1
        self.ke = np.searchsorted(self.z, self.zc) - 1
        self.vol = (np.diff(self.x)[self.ie] * np.diff(self.y)[self.je] * np.diff(self.z)[self.ke]) * UM ** 3
        # node grid index: node n has coordinates p[:, n]; map to (ix, iy, iz)
        p = self.mesh.p / UM
        self.ix = np.searchsorted(self.x, p[0] - 1e-9 * (1 + abs(p[0])))
        self.iy = np.searchsorted(self.y, p[1] - 1e-9 * (1 + abs(p[1])))
        self.iz = np.searchsorted(self.z, p[2] - 1e-9 * (1 + abs(p[2])))
        self.grid_of_node = np.ravel_multi_index((self.ix, self.iy, self.iz), (len(self.x), len(self.y), len(self.z)))

    def assemble(self, kxy, kz):
        self.K = asm(_cond, self.basis, kxy=self.b0.interpolate(kxy), kz=self.b0.interpolate(kz))
        self.robin = []
        self.H = sp.csr_matrix(self.K.shape)
        self.hb = np.zeros(self.K.shape[0])
        return self

    def add_robin(self, facets, h, tinf):
        fb = FacetBasis(self.mesh, ElementHex1(), facets=facets)
        H = asm(_robin_a, fb, h=h, tinf=tinf)
        b = asm(_robin_b, fb, h=h, tinf=tinf)
        self.H = self.H + H
        self.hb = self.hb + b
        self.robin.append((fb, h, tinf, H, b))
        return len(self.robin) - 1

    def facets_where(self, f):
        return self.mesh.facets_satisfying(lambda X: f(X[0] / UM, X[1] / UM, X[2] / UM))

    def load(self, q):
        return asm(_src, self.basis, q=self.b0.interpolate(q))

    def factor(self, dirichlet=None, method="auto"):
        A = (self.K + self.H).tocsr()
        self._dir = dirichlet
        n = A.shape[0]
        self._amg = (method == "amg") or (method == "auto" and n > 160000)
        if self._amg:
            import pyamg
            I = np.arange(n) if dirichlet is None else np.setdiff1d(np.arange(n), dirichlet)
            self._I = I; self._A = A
            AII = A[I][:, I].tocsr()
            # symmetric diagonal scaling helps the thin, high-aspect elements
            d = 1.0 / np.sqrt(AII.diagonal())
            self._d = d
            S = sp.diags(d) @ AII @ sp.diags(d)
            self._ml = pyamg.smoothed_aggregation_solver(S.tocsr(), symmetry="symmetric", max_coarse=2000)
            self._S = S
            return self
        if dirichlet is None:
            self._A = A
            self._lu = spla.splu(A.tocsc())
        else:
            I = np.setdiff1d(np.arange(A.shape[0]), dirichlet)
            self._I = I
            self._A = A
            self._lu = spla.splu(A[I][:, I].tocsc())
        return self

    def solve(self, f, g=None, tol=1e-11):
        rhs = f + self.hb
        if getattr(self, "_amg", False):
            T = np.zeros(len(rhs))
            if self._dir is not None:
                T[self._dir] = g
                r = rhs[self._I] - self._A[self._I][:, self._dir] @ g
            else:
                r = rhs
            res = []
            y = self._ml.solve(self._d * r, tol=tol, accel="cg", maxiter=3000, residuals=res)
            self.amg_iters = len(res)
            T[self._I] = self._d * y
            return T
        if self._dir is None:
            return self._lu.solve(rhs)
        T = np.zeros(len(rhs))
        T[self._dir] = g
        T[self._I] = self._lu.solve(rhs[self._I] - self._A[self._I][:, self._dir] @ g)
        return T

    def robin_flux(self, T, i):
        """Heat leaving through Robin set i (W)."""
        fb, h, tinf, H, b = self.robin[i]
        return float(T @ (H @ np.ones_like(T)) * 0 + (H @ T).sum() - b.sum())

    def dirichlet_flux(self, T, f):
        """Heat leaving through the Dirichlet nodes (W) = minus the sum of the nodal reactions (K T - f) there."""
        r = self._A @ T - f - self.hb
        return float(-r[self._dir].sum())

    def grid(self, T):
        G = np.empty(len(self.x) * len(self.y) * len(self.z))
        G[self.grid_of_node] = T
        return G.reshape(len(self.x), len(self.y), len(self.z))


def lines(breaks, sizes):
    """Node coordinates through the given break points; sizes[i] = max element size in interval i (or an int count)."""
    out = [breaks[0]]
    for a, b, s in zip(breaks[:-1], breaks[1:], sizes):
        n = s if isinstance(s, (int, np.integer)) else max(int(np.ceil((b - a) / s - 1e-9)), 1)
        out += list(np.linspace(a, b, n + 1)[1:])
    return np.array(out)
