"""Direct Poisson solver for grids whose unknowns form a rectangle.

With one permittivity and electrodes only along whole sides of the box, the bilinear finite element
matrix separates into 1D stiffness and mass matrices,

    A = Kz (x) My + Mz (x) Ky,

and the generalized eigenvectors V of the pair (Ky, My) turn it into one independent tridiagonal
system per mode, (Kz + lambda_k Mz) x_k = b_k (tensor product method of R. E. Lynch, J. R. Rice and
D. H. Thomas, Numer. Math. 6, 185 (1964)).  The result is the exact solution of the same linear
system, so it agrees with a sparse factorisation to round-off.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.linalg import eigh


@njit(parallel=True, fastmath=True, cache=True)
def _solve(b, V, low, piv, up):
    """b[i, j]: right-hand side.  V[j, k]: modes.  low/piv/up[i, k]: factors of the tridiagonal systems."""
    n, m = b.shape
    c = np.empty((n, m))
    x = np.empty((n, m))
    for i in prange(n):
        row = c[i]
        row[:] = 0.0
        for j in range(m):
            f = b[i, j]
            for k in range(m):
                row[k] += f * V[j, k]
    for i in range(1, n):
        for k in range(m):
            c[i, k] -= low[i, k] * c[i - 1, k]
    for k in range(m):
        c[n - 1, k] *= piv[n - 1, k]
    for i in range(n - 2, -1, -1):
        for k in range(m):
            c[i, k] = c[i, k] * piv[i, k] - up[i, k] * c[i + 1, k]
    for i in prange(n):
        for j in range(m):
            s = 0.0
            for k in range(m):
                s += V[j, k] * c[i, k]
            x[i, j] = s
    return x


def _line_matrices(x, weight, periodic):
    """Stiffness and mass matrix of linear elements on the nodes ``x`` with weight 1 or x."""
    n = len(x)
    h = np.diff(x)
    a, b = (x[:-1], x[1:]) if weight else (np.ones(n - 1), np.ones(n - 1))
    K, M = np.zeros((n, n)), np.zeros((n, n))
    i = np.arange(n - 1)
    k = 0.5 * (a + b) / h
    np.add.at(K, (i, i), k)
    np.add.at(K, (i + 1, i + 1), k)
    np.add.at(M, (i, i), h * (3 * a + b) / 12)
    np.add.at(M, (i + 1, i + 1), h * (a + 3 * b) / 12)
    K[i, i + 1] = K[i + 1, i] = -k
    M[i, i + 1] = M[i + 1, i] = h * (a + b) / 12
    if periodic:                         # the last node is the first one
        for A in (K, M):
            A[0] += A[-1]
            A[:, 0] += A[:, -1]
        K, M = K[:-1, :-1], M[:-1, :-1]
    return K, M


def _tridiagonal(A):
    return not np.triu(A, 2).any() and not np.tril(A, -2).any()


class FastPoisson:
    """Solver with the interface of a SciPy factorisation: ``solve(b)`` for the free nodes."""

    def __init__(self, shape, swap, V, low, piv, up):
        self.shape, self.swap = shape, swap
        self.V, self.low, self.piv, self.up = V, low, piv, up

    def solve(self, b):
        b = b.reshape(self.shape)
        if self.swap:
            return _solve(np.ascontiguousarray(b.T), self.V, self.low, self.piv, self.up).T.ravel()
        return _solve(b, self.V, self.low, self.piv, self.up).ravel()

    @classmethod
    def build(cls, grid, free, eps, matrix, factor_size, periodic_z=False, periodic_y=False):
        """The solver, or None where the problem does not separate or the sparse factors are cheaper.

        ``free``: mask of the unknowns on the independent nodes; ``eps``: permittivity of the cells
        (F/m); ``matrix``: the assembled matrix of the unknowns, used as the check;
        ``factor_size``: number of nonzeros in its sparse factors."""
        if grid.dim != 2 or not free.any() or np.ptp(eps) > 0:
            return None
        rows, cols = free.any(axis=1), free.any(axis=0)
        if free.sum() != rows.sum() * cols.sum():
            return None
        shape = (int(rows.sum()), int(cols.sum()))
        lines = []
        for x, use, weight, periodic in ((grid.z, rows, False, periodic_z), (grid.y, cols, grid.rz, periodic_y)):
            K, M = _line_matrices(np.asarray(x, float), weight, periodic)
            lines.append((K[np.ix_(use, use)], M[np.ix_(use, use)]))
        best = None
        for swap in (False, True):       # modes along y, or along z
            (Kl, Ml), modes = (lines[1], lines[0]) if swap else (lines[0], lines[1])
            n, m = len(Kl), len(modes[0])
            if _tridiagonal(Kl) and _tridiagonal(Ml) and (best is None or m < best[1]):
                best = swap, m, n, Kl, Ml, modes
        # one multiply-add per entry of the dense transforms, which are contiguous and run in
        # parallel, against two scattered ones per entry of the sparse factors
        if best is None or best[1] * best[1] * best[2] > 2 * factor_size:
            return None
        swap, m, n, Kl, Ml, (Km, Mm) = best
        lam, V = eigh(Km, Mm)
        eps0 = float(eps.flat[0])
        diag = eps0 * (np.diag(Kl)[:, None] + np.diag(Ml)[:, None] * lam)
        off = eps0 * (np.diag(Kl, 1)[:, None] + np.diag(Ml, 1)[:, None] * lam)
        low, piv, up = np.zeros((n, m)), np.empty((n, m)), np.zeros((n, m))
        piv[0] = 1.0 / diag[0]
        for i in range(1, n):
            up[i - 1] = off[i - 1] * piv[i - 1]
            low[i] = up[i - 1]
            piv[i] = 1.0 / (diag[i] - low[i] * off[i - 1])
        if not (np.isfinite(piv).all() and (piv > 0).all()):
            return None
        solver = cls(shape, swap, np.ascontiguousarray(V), low, piv, up)
        x = np.random.default_rng(0).standard_normal(shape[0] * shape[1])   # known solution
        if np.abs(solver.solve(matrix @ x) - x).max() > 1e-9 * np.abs(x).max():
            return None
        return solver
