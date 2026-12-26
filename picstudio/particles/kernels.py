"""Numba-compiled particle kernels: motion, field gathering, deposition, boundaries.

The motion, gathering and deposition kernels are written from the published equations:

* Lorentz force, leapfrog: J. P. Boris, Proc. 4th Conf. Num. Sim. Plasmas (1970), p. 3;
  J.-L. Vay, Phys. Plasmas 15, 056701 (2008); A. V. Higuera and J. R. Cary, Phys. Plasmas 24,
  052104 (2017).
* Linear (cloud-in-cell) weighting: C. K. Birdsall and A. B. Langdon, Plasma Physics via Computer
  Simulation (1985); the energy-conserving gather is the gradient of that weighting.
* Charge-conserving current: T. Zh. Esirkepov, Comput. Phys. Commun. 135, 144 (2001), used here
  in closed form for the linear shape (see "Current of moving charges" below).

docs/THEORY.md gives the derivations.

Component ordering of vectors (velocity u = gamma*v, E, B):
    1D-Z  : (z, y, x)       left-handed   -> hand = -1  (v x B gets a minus sign)
    2D-ZY : (z, y, x)       left-handed   -> hand = -1
    2D-RZ : (z, r, theta)   right-handed  -> hand = +1

All deposit kernels are thread-parallel over particle chunks with private
grid buffers (no race conditions), reduced at the end.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

C_LIGHT = 299792458.0
INV_C2 = 1.0 / C_LIGHT ** 2
SERIAL_THRESHOLD = 20000      # below this many particles the serial kernels are used
BORIS, VAY, HIGUERA_CARY = 0, 1, 2      # values of ``pusher``


def _dual(func):
    """Compile ``func`` twice: thread-parallel (returned) and serial (its ``.serial`` attribute).
    The serial copy gets its own name so the two variants never share an on-disk cache entry."""
    import types
    fser = types.FunctionType(func.__code__, func.__globals__, func.__name__ + "_serial",
                              func.__defaults__, func.__closure__)
    fser.__qualname__ = func.__qualname__ + "_serial"
    par = njit(parallel=True, fastmath=True, cache=True, nogil=True, error_model="numpy")(func)
    par.serial = njit(parallel=False, fastmath=True, cache=True, nogil=True, error_model="numpy")(fser)
    return par


def pick(kernel, n):
    """Return the serial variant of a dual kernel for small particle numbers."""
    return kernel.serial if n < SERIAL_THRESHOLD else kernel


# ============================================================================
#  Linear weighting.  Positions are logical (in cells): x lies in cell i, a = x - i, and the
#  two nodes of the cell get the weights 1 - a and a.  A field that is staggered along an axis is
#  constant over the cell in that direction.
# ============================================================================
@njit(inline="always")
def _cell_of(x, cells):
    """Index of the cell that holds x, limited to the grid."""
    i = int(x)
    if i >= cells:
        i = cells - 1
    if i < 0:
        i = 0
    return i


@njit(inline="always")
def _lerp(v0, v1, a):
    return v0 + a * (v1 - v0)


@njit(inline="always")
def _bilerp(A, i, j, a, b):
    """Bilinear value of a nodal array in cell (i, j)."""
    return _lerp(_lerp(A[i, j], A[i, j + 1], b), _lerp(A[i + 1, j], A[i + 1, j + 1], b), a)


@njit(cache=True, nogil=True)
def interp_1d(A, zq, zmin, dz, nz):
    """Linear interpolation of a nodal array; positions outside take the edge value."""
    out = np.empty(len(zq))
    for p in range(len(zq)):
        x = min(max((zq[p] - zmin) / dz, 0.0), float(nz))
        i = _cell_of(x, nz)
        out[p] = _lerp(A[i], A[i + 1], x - i)
    return out


@njit(cache=True, nogil=True)
def interp_2d(A, zq, yq, zmin, ymin, dz, dy, nz, ny):
    """Bilinear interpolation of a nodal array; positions outside take the edge value."""
    out = np.empty(len(zq))
    for p in range(len(zq)):
        x = min(max((zq[p] - zmin) / dz, 0.0), float(nz))
        y = min(max((yq[p] - ymin) / dy, 0.0), float(ny))
        i, j = _cell_of(x, nz), _cell_of(y, ny)
        out[p] = _bilerp(A, i, j, x - i, y - j)
    return out


# ============================================================================
#  Field gathering, P = (E0, E1, E2, B0, B1, B2) at the particles
#    * momentum-conserving: nodal fields, linear weights in every direction;
#    * energy-conserving: the gradient of the interpolated potential (ES), or every Yee component
#      from its own staggered points, constant along its staggered axis (EM).  This is the gather
#      whose work equals the change of field energy caused by the linear deposit.
# ============================================================================
@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_nodal_1d(F, zl, n, nz, P):
    for p in prange(n):
        i = _cell_of(zl[p], nz)
        a = zl[p] - i
        for c in range(6):
            P[c, p] = _lerp(F[c, i], F[c, i + 1], a)


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_nodal_2d(F, zl, yl, n, nz, ny, P):
    for p in prange(n):
        i, j = _cell_of(zl[p], nz), _cell_of(yl[p], ny)
        a, b = zl[p] - i, yl[p] - j
        for c in range(6):
            P[c, p] = _bilerp(F[c], i, j, a, b)


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_ec_es_1d(phi, zl, hz, n, nz, P):
    """Adds E = -d(phi)/dz of the linear interpolant of phi to P[0]."""
    for p in prange(n):
        i = _cell_of(zl[p], nz)
        P[0, p] -= (phi[i + 1] - phi[i]) / hz[i]


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_ec_es_2d(phi, zl, yl, hz, hy, n, nz, ny, P):
    """Adds E = -grad of the bilinear interpolant of phi to P[0:2]."""
    for p in prange(n):
        i, j = _cell_of(zl[p], nz), _cell_of(yl[p], ny)
        p00, p01, p10, p11 = phi[i, j], phi[i, j + 1], phi[i + 1, j], phi[i + 1, j + 1]
        P[0, p] -= _lerp(p10 - p00, p11 - p01, yl[p] - j) / hz[i]
        P[1, p] -= _lerp(p01 - p00, p11 - p10, zl[p] - i) / hy[j]


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_ec_yee_1d(E0, E1, E2, B1, B2, zl, n, nz, P):
    """Adds the 1D Yee fields to P: E0, B1, B2 per cell, E1, E2 linear between the nodes."""
    for p in prange(n):
        i = _cell_of(zl[p], nz)
        a = zl[p] - i
        P[0, p] += E0[i]
        P[1, p] += _lerp(E1[i], E1[i + 1], a)
        P[2, p] += _lerp(E2[i], E2[i + 1], a)
        P[4, p] += B1[i]
        P[5, p] += B2[i]


@njit(inline="always")
def _yee_at(E0, E1, E2, B0, B1, B2, i, j, a, b):
    """Energy-conserving value of the six 2D Yee components in cell (i, j).  Staggering:
    E0 (i+1/2, j), E1 (i, j+1/2), E2 (i, j), B0 (i, j+1/2), B1 (i+1/2, j), B2 (i+1/2, j+1/2)."""
    return (_lerp(E0[i, j], E0[i, j + 1], b), _lerp(E1[i, j], E1[i + 1, j], a),
            _bilerp(E2, i, j, a, b),
            _lerp(B0[i, j], B0[i + 1, j], a), _lerp(B1[i, j], B1[i, j + 1], b), B2[i, j])


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def gather_ec_yee_2d(E0, E1, E2, B0, B1, B2, zl, yl, n, nz, ny, P):
    """Adds the 2D Yee fields to P (see ``_yee_at``)."""
    for p in prange(n):
        i, j = _cell_of(zl[p], nz), _cell_of(yl[p], ny)
        f = _yee_at(E0, E1, E2, B0, B1, B2, i, j, zl[p] - i, yl[p] - j)
        for c in range(6):
            P[c, p] += f[c]


# ============================================================================
#  Lorentz force over one step, u = gamma v, T = (q dt / 2m) B, eps = (q dt / 2m) E
#
#  A magnetic half step with a fixed gamma is the linear equation m = w + m x t, t = T / gamma.
#  All three schemes need only its solution (``_magnetic_mean``) and differ in w and gamma:
#
#    Boris          w = u + eps,                gamma of w,        u' = 2 m - w + eps
#    Higuera-Cary   w = u + eps,                gamma of the mean, u' = 2 m - w + eps
#    Vay            w = u + 2 eps + v x T,      gamma of u',       u' = m
#
#  In the last two gamma is itself unknown; with gamma_w that of w it satisfies
#  gamma^4 - (gamma_w^2 - T^2) gamma^2 - (T^2 + (w.T)^2 / c^2) = 0  (``_implicit_gamma``).
# ============================================================================
@njit(inline="always", fastmath=True)
def _magnetic_mean(w0, w1, w2, t0, t1, t2):
    """Solve m = w + m x t."""
    along = w0 * t0 + w1 * t1 + w2 * t2
    k = 1.0 / (1.0 + t0 * t0 + t1 * t1 + t2 * t2)
    return (k * (w0 + along * t0 + (w1 * t2 - w2 * t1)),
            k * (w1 + along * t1 + (w2 * t0 - w0 * t2)),
            k * (w2 + along * t2 + (w0 * t1 - w1 * t0)))


@njit(inline="always", fastmath=True)
def _implicit_gamma(gw2, w0, w1, w2, T0, T1, T2, ic2):
    TT = T0 * T0 + T1 * T1 + T2 * T2
    wT = w0 * T0 + w1 * T1 + w2 * T2
    half = 0.5 * (gw2 - TT)
    return math.sqrt(half + math.sqrt(half * half + TT + wT * wT * ic2))


@njit(inline="always", fastmath=True)
def _momentum(u0, u1, u2, E0, E1, E2, B0, B1, B2, qm, dt, hand, ic2, pusher):
    """u after dt in the given fields; hand = +-1 is the orientation of the vector basis and
    ic2 = 1/c^2 (0 for classical motion)."""
    h = 0.5 * qm * dt
    e0, e1, e2 = h * E0, h * E1, h * E2
    T0, T1, T2 = h * hand * B0, h * hand * B1, h * hand * B2
    w0, w1, w2 = u0 + e0, u1 + e1, u2 + e2
    if pusher == VAY:
        ig = 1.0 / math.sqrt(1.0 + (u0 * u0 + u1 * u1 + u2 * u2) * ic2)
        w0 += e0 + ig * (u1 * T2 - u2 * T1)
        w1 += e1 + ig * (u2 * T0 - u0 * T2)
        w2 += e2 + ig * (u0 * T1 - u1 * T0)
    g2 = 1.0 + (w0 * w0 + w1 * w1 + w2 * w2) * ic2
    if pusher == BORIS:
        ig = 1.0 / math.sqrt(g2)
    else:
        ig = 1.0 / _implicit_gamma(g2, w0, w1, w2, T0, T1, T2, ic2)
    m0, m1, m2 = _magnetic_mean(w0, w1, w2, ig * T0, ig * T1, ig * T2)
    if pusher == VAY:
        return m0, m1, m2
    return 2.0 * m0 - w0 + e0, 2.0 * m1 - w1 + e1, 2.0 * m2 - w2 + e2


@njit(inline="always", fastmath=True)
def _drift_rz(r, ur, ut, s):
    """Straight flight in the plane normal to the axis, from (r, 0) by s (ur, ut).
    Returns the new radius and (ur, ut) in the local basis there."""
    a, b = r + s * ur, s * ut
    rn = math.sqrt(a * a + b * b)
    if rn == 0.0:
        return 0.0, ur, ut
    a, b = a / rn, b / rn
    return rn, a * ur + b * ut, a * ut - b * ur


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def push_fields_1d(z, u0, u1, u2, n, P, qm, dt, hand, ic2, pusher, move):
    """Advance u by dt with the gathered fields P and, if ``move``, z with the new velocity."""
    for p in prange(n):
        a, b, c = _momentum(u0[p], u1[p], u2[p], P[0, p], P[1, p], P[2, p], P[3, p], P[4, p], P[5, p],
                            qm, dt, hand, ic2, pusher)
        u0[p], u1[p], u2[p] = a, b, c
        if move:
            z[p] += dt * a / math.sqrt(1.0 + (a * a + b * b + c * c) * ic2)


@njit(fastmath=True, cache=True, nogil=True, parallel=True)
def push_fields_2d(z, y, u0, u1, u2, n, P, qm, dt, hand, rz, ic2, pusher, move):
    """As ``push_fields_1d`` for (z, y), or for (z, r) with ``rz``."""
    for p in prange(n):
        a, b, c = _momentum(u0[p], u1[p], u2[p], P[0, p], P[1, p], P[2, p], P[3, p], P[4, p], P[5, p],
                            qm, dt, hand, ic2, pusher)
        if move:
            s = dt / math.sqrt(1.0 + (a * a + b * b + c * c) * ic2)
            z[p] += s * a
            if rz:
                y[p], b, c = _drift_rz(y[p], b, c, s)
            else:
                y[p] += s * b
        u0[p], u1[p], u2[p] = a, b, c


# ``gather_push_*`` do the gather and the push of a uniform grid in one pass over the particles.
# ``source`` adds the energy-conserving part to the nodal fields F: 0 none, 1 the potential phi (ES),
# 2 the Yee fields (EM).  ``nodal`` = False skips F, for F = 0.
#
# The particles are handled in blocks that stay in the processor cache.  Every step of a block is a
# short loop without branches or range checks, which the compiler turns into vector instructions.
# The rows of the block buffer W are u0 u1 u2, E0 E1 E2 B0 B1 B2, dt/gamma, and the positions in
# the cell along both axes.
BLOCK = 256


def _vector(**options):
    return njit(fastmath=True, cache=True, nogil=True, error_model="numpy", **options)


@njit(inline="always", fastmath=True)
def _momentum_loop(W, qm, dt, hand, ic2, pusher):
    u0, u1, u2, e0, e1, e2, b0, b1, b2, s = W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7], W[8], W[9]
    for k in range(BLOCK):
        a, b, c = _momentum(u0[k], u1[k], u2[k], e0[k], e1[k], e2[k], b0[k], b1[k], b2[k],
                            qm, dt, hand, ic2, pusher)
        u0[k], u1[k], u2[k] = a, b, c
        s[k] = dt / math.sqrt(1.0 + (a * a + b * b + c * c) * ic2)


@_vector()
def _momentum_block(W, qm, dt, hand, ic2, pusher):
    if pusher == BORIS:                  # one loop per scheme, each without a branch
        _momentum_loop(W, qm, dt, hand, ic2, BORIS)
    elif pusher == VAY:
        _momentum_loop(W, qm, dt, hand, ic2, VAY)
    else:
        _momentum_loop(W, qm, dt, hand, ic2, HIGUERA_CARY)


@_vector()
def _locate_block(x, xmin, dx, cells, cell, frac):
    """Cell of every particle and its position in the cell."""
    for k in range(len(x)):
        v = (x[k] - xmin) / dx
        i = min(max(int(v), 0), cells - 1)
        cell[k] = i
        frac[k] = v - i


@_vector()
def _add_line(A, cell, step, frac, out):
    """Add the linear value between the entries ``cell`` and ``cell + step`` of the flat array A."""
    st = np.uint64(step)
    for k in range(len(cell)):
        m = np.uint64(cell[k])
        v = A[m]
        out[k] += v + frac[k] * (A[m + st] - v)


@_vector()
def _add_square(A, cell, row, a, b, out):
    """Add the bilinear value of the flat nodal array A with ``row`` nodes along y."""
    one, up = np.uint64(1), np.uint64(row)
    for k in range(len(cell)):
        m = np.uint64(cell[k])
        lo, hi = A[m], A[m + up]
        lo += b[k] * (A[m + one] - lo)
        hi += b[k] * (A[m + up + one] - hi)
        out[k] += lo + a[k] * (hi - lo)


@_vector()
def _load_block(W, u0, u1, u2):
    m = len(u0)
    W[0, :m] = u0
    W[1, :m] = u1
    W[2, :m] = u2
    W[3:9] = 0.0


@_vector()
def _gather_push_block_1d(z, u0, u1, u2, zmin, dz, nz, nodal, F, source, phi, hz, E0, E1, E2, B1, B2,
                          qm, dt, hand, ic2, pusher, W, cell):
    m = len(z)
    a = W[10, :m]
    _locate_block(z, zmin, dz, nz, cell, a)
    _load_block(W, u0, u1, u2)
    if nodal:
        for f in range(6):
            _add_line(F[f], cell, 1, a, W[3 + f, :m])
    if source == 1:
        for k in range(m):
            i = cell[k]
            W[3, k] -= (phi[i + 1] - phi[i]) / hz[i]
    elif source == 2:
        for k in range(m):
            i = cell[k]
            W[3, k] += E0[i]
            W[7, k] += B1[i]
            W[8, k] += B2[i]
        _add_line(E1, cell, 1, a, W[4, :m])
        _add_line(E2, cell, 1, a, W[5, :m])
    _momentum_block(W, qm, dt, hand, ic2, pusher)
    u0[:], u1[:], u2[:] = W[0, :m], W[1, :m], W[2, :m]
    s = W[9]
    for k in range(m):
        z[k] += s[k] * u0[k]


@_vector(parallel=True)
def gather_push_1d(z, u0, u1, u2, n, zmin, dz, nz, nodal, F, source, phi, hz, E0, E1, E2, B1, B2,
                   qm, dt, hand, ic2, pusher):
    blocks = (n + BLOCK - 1) // BLOCK
    batch = min(max(blocks // 16, 1), 32)        # blocks that share one buffer
    for t in prange((blocks + batch - 1) // batch):
        W, cell = np.zeros((11, BLOCK)), np.empty(BLOCK, np.int64)
        for q in range(t * batch, min((t + 1) * batch, blocks)):
            c = slice(q * BLOCK, min((q + 1) * BLOCK, n))
            _gather_push_block_1d(z[c], u0[c], u1[c], u2[c], zmin, dz, nz, nodal, F, source, phi, hz,
                                  E0, E1, E2, B1, B2, qm, dt, hand, ic2, pusher, W,
                                  cell[:c.stop - c.start])


@_vector()
def _gather_push_block_2d(z, y, u0, u1, u2, zmin, ymin, dz, dy, nz, ny, nodal, F, source, phi, hz, hy,
                          E0, E1, E2, B0, B1, B2, qm, dt, hand, rz, ic2, pusher, W, cell, cell_y):
    m = len(z)
    a, b, row = W[10, :m], W[11, :m], ny + 1
    _locate_block(z, zmin, dz, nz, cell, a)
    _locate_block(y, ymin, dy, ny, cell_y, b)
    _load_block(W, u0, u1, u2)
    if source == 1:
        for k in range(m):
            i, j = cell[k], cell_y[k]
            p00, p01, p10, p11 = phi[i, j], phi[i, j + 1], phi[i + 1, j], phi[i + 1, j + 1]
            W[3, k] -= _lerp(p10 - p00, p11 - p01, b[k]) / hz[i]
            W[4, k] -= _lerp(p01 - p00, p11 - p10, a[k]) / hy[j]
    elif source == 2:
        for k in range(m):
            f0, f1, f2, g0, g1, g2 = _yee_at(E0, E1, E2, B0, B1, B2, cell[k], cell_y[k], a[k], b[k])
            W[3, k] += f0
            W[4, k] += f1
            W[5, k] += f2
            W[6, k] += g0
            W[7, k] += g1
            W[8, k] += g2
    if nodal:
        for k in range(m):
            cell[k] = cell[k] * row + cell_y[k]
        for f in range(6):
            _add_square(F[f].reshape(-1), cell, row, a, b, W[3 + f, :m])
    _momentum_block(W, qm, dt, hand, ic2, pusher)
    s = W[9]
    for k in range(m):
        z[k] += s[k] * W[0, k]
    if rz:
        for k in range(m):
            y[k], W[1, k], W[2, k] = _drift_rz(y[k], W[1, k], W[2, k], s[k])
    else:
        for k in range(m):
            y[k] += s[k] * W[1, k]
    u0[:], u1[:], u2[:] = W[0, :m], W[1, :m], W[2, :m]


@_vector(parallel=True)
def gather_push_2d(z, y, u0, u1, u2, n, zmin, ymin, dz, dy, nz, ny, nodal, F, source, phi, hz, hy,
                   E0, E1, E2, B0, B1, B2, qm, dt, hand, rz, ic2, pusher):
    blocks = (n + BLOCK - 1) // BLOCK
    batch = min(max(blocks // 16, 1), 32)        # blocks that share one buffer
    for t in prange((blocks + batch - 1) // batch):
        W, cell = np.zeros((12, BLOCK)), np.empty((2, BLOCK), np.int64)
        for q in range(t * batch, min((t + 1) * batch, blocks)):
            c = slice(q * BLOCK, min((q + 1) * BLOCK, n))
            m = c.stop - c.start
            _gather_push_block_2d(z[c], y[c], u0[c], u1[c], u2[c], zmin, ymin, dz, dy, nz, ny, nodal, F,
                                  source, phi, hz, hy, E0, E1, E2, B0, B1, B2, qm, dt, hand, rz, ic2,
                                  pusher, W, cell[0, :m], cell[1, :m])


# ============================================================================
#  Charge deposit (linear weighting), total charge per node
# ============================================================================
@_dual
def deposit_1d(z, w, n, q, zmin, dz, nz, nchunk):
    part = np.zeros((nchunk, nz + 1))
    for k in prange(nchunk):
        A = part[k]
        for p in range(k * n // nchunk, (k + 1) * n // nchunk):
            x = (z[p] - zmin) / dz
            i = _cell_of(x, nz)
            right = q * w[p] * (x - i)
            A[i] += q * w[p] - right
            A[i + 1] += right
    return _sum_chunks(part)


@_dual
def deposit_2d(z, y, w, n, q, zmin, ymin, dz, dy, nz, ny, nchunk):
    part = np.zeros((nchunk, (nz + 1) * (ny + 1)))
    row = ny + 1
    for k in prange(nchunk):
        A = part[k]
        for p in range(k * n // nchunk, (k + 1) * n // nchunk):
            x, v = (z[p] - zmin) / dz, (y[p] - ymin) / dy
            i, j = _cell_of(x, nz), _cell_of(v, ny)
            m = i * row + j
            hi = q * w[p] * (x - i)
            lo = q * w[p] - hi
            b = v - j
            A[m] += lo - lo * b
            A[m + 1] += lo * b
            A[m + row] += hi - hi * b
            A[m + row + 1] += hi * b
    return _sum_chunks(part).reshape((nz + 1, ny + 1))


@njit(cache=True, nogil=True, inline="always")
def _sum_chunks(part):
    out = part[0].copy()
    for k in range(1, part.shape[0]):
        out += part[k]
    return out


# ============================================================================
#  Current of moving charges (Esirkepov's scheme for the linear shape)
#
#  A linear-shape charge at x has the part  N_f(x) = clip(x - f, 0, 1)  beyond the face between
#  nodes f and f+1.  A move x0 -> x1 therefore carries N_f(x1) - N_f(x0) through that face, whatever
#  the path: this is the solution of the discrete continuity equation, without a running sum over
#  the nodes.  In 2D the flux through a z-face at node row j is shared with the time average of the
#  shape in y, (S_j(y0) + S_j(y1)) / 2, and vice versa.  The current normal to the plane uses the
#  time average of S_i(x) S_j(y) for shapes that change linearly during the step,
#  [2 (S_i S_j)_0 + 2 (S_i S_j)_1 + S_i0 S_j1 + S_i1 S_j0] / 6.
# ============================================================================
@njit(inline="always")
def _beyond(x, f):
    """Part of a unit linear-shape charge at x beyond the face f+1/2."""
    return min(max(x - f, 0.0), 1.0)


@njit(inline="always")
def _hat(x, node):
    return max(0.0, 1.0 - abs(x - node))


@njit(inline="always", fastmath=True)
def _out_of_plane(sz0, sz1, sy0, sy1):
    """Time average of the product of two linearly changing weights."""
    return (sz0 * (2.0 * sy0 + sy1) + sz1 * (sy0 + 2.0 * sy1)) / 6.0


@_dual
def esirkepov_1d(zo, zn, u0, u1, u2, w, n, q, zmin, dz, NZ, G, nchunk, rel):
    """Returns (Fz, Q1, Q2):  Fz[k] = charge crossing face k+1/2 during the step,
    Q1/Q2 = sum q w v_{1,2} * (S0+S1)/2 at nodes.  Arrays include G guard nodes."""
    part = np.zeros((nchunk, 3 * NZ))
    ic2 = INV_C2 if rel else 0.0
    for k in prange(nchunk):
        A = part[k]
        for p in range(k * n // nchunk, (k + 1) * n // nchunk):
            a, b = (zo[p] - zmin) / dz + G, (zn[p] - zmin) / dz + G
            i0, i1 = int(min(a, b)), int(max(a, b))
            qw = q * w[p]
            half = 0.5 * qw / math.sqrt(1.0 + (u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]) * ic2)
            for i in range(i0, i1 + 1):
                A[i] += qw * (_beyond(b, i) - _beyond(a, i))
            for i in range(i0, i1 + 2):
                s = half * (_hat(a, i) + _hat(b, i))
                A[NZ + i] += s * u1[p]
                A[2 * NZ + i] += s * u2[p]
    out = _sum_chunks(part)
    return out[:NZ].copy(), out[NZ:2 * NZ].copy(), out[2 * NZ:].copy()


@njit(inline="always", fastmath=True)
def _short_move(a, b):
    """For a move a -> b inside [0, 2]: charge beyond the first two faces before and after, so
    that the weights of nodes 0, 1, 2 are 1 - n1, n1 - n2, n2."""
    a1, b1 = min(a, 1.0), min(b, 1.0)
    return a1, a - a1, b1, b - b1


@njit(inline="always", fastmath=True)
def _add_long_move_2d(Fz, Fy, Q2, a, b, c, d, qw, qv):
    """``_add_short_move_2d`` for a move of any length."""
    j0, j1 = int(min(c, d)), int(max(c, d))
    for i in range(int(min(a, b)), int(max(a, b)) + 2):
        sa, sb = _hat(a, i), _hat(b, i)
        through = 0.5 * qw * (_beyond(b, i) - _beyond(a, i))
        half = 0.5 * qw * (sa + sb)
        for j in range(j0, j1 + 2):
            sc, sd = _hat(c, j), _hat(d, j)
            Fz[i, j] += through * (sc + sd)
            Fy[i, j] += half * (_beyond(d, j) - _beyond(c, j))
            Q2[i, j] += qv * _out_of_plane(sa, sb, sc, sd)


@njit(inline="always", fastmath=True)
def _add_short_move_2d(Fz, Fy, Q2, a, b, c, d, qw, qv):
    """Add the fluxes of a charge qw that moves from (a, c) to (b, d), and its moment qv W.

    For moves up to one cell per axis, which touch at most two faces and three nodes: the fixed
    loops have no data-dependent branches, so the compiler can vectorise them."""
    i0, j0 = int(min(a, b)), int(min(c, d))
    a1, a2, b1, b2 = _short_move(a - i0, b - i0)
    c1, c2, d1, d2 = _short_move(c - j0, d - j0)
    sa, sb = (1.0 - a1, a1 - a2, a2), (1.0 - b1, b1 - b2, b2)
    sc, sd = (1.0 - c1, c1 - c2, c2), (1.0 - d1, d1 - d2, d2)
    fz = (0.5 * qw * (b1 - a1), 0.5 * qw * (b2 - a2))
    fy = (0.5 * qw * (d1 - c1), 0.5 * qw * (d2 - c2))
    for i in range(2):
        for j in range(3):
            Fz[i0 + i, j0 + j] += fz[i] * (sc[j] + sd[j])
    for i in range(3):
        mean = sa[i] + sb[i]
        for j in range(2):
            Fy[i0 + i, j0 + j] += mean * fy[j]
        before, after = qv / 6.0 * (sa[i] + mean), qv / 6.0 * (sb[i] + mean)
        for j in range(3):
            Q2[i0 + i, j0 + j] += before * sc[j] + after * sd[j]


@njit(fastmath=True, cache=True, nogil=True)
def _add_moves_2d(Fz, Fy, Q2, p0, p1, zo, yo, zn, yn, u0, u1, u2, w, q, zmin, ymin, dz, dy, G, ic2):
    """Deposit particles p0 ... p1-1."""
    longest = 0.0
    for p in range(p0, p1):
        longest = max(longest, abs(zn[p] - zo[p]) / dz, abs(yn[p] - yo[p]) / dy)
    if longest <= 1.0:
        for p in range(p0, p1):
            qw = q * w[p]
            qv = qw * u2[p] / math.sqrt(1.0 + (u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]) * ic2)
            _add_short_move_2d(Fz, Fy, Q2, (zo[p] - zmin) / dz + G, (zn[p] - zmin) / dz + G,
                               (yo[p] - ymin) / dy + G, (yn[p] - ymin) / dy + G, qw, qv)
    else:
        for p in range(p0, p1):
            qw = q * w[p]
            qv = qw * u2[p] / math.sqrt(1.0 + (u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]) * ic2)
            _add_long_move_2d(Fz, Fy, Q2, (zo[p] - zmin) / dz + G, (zn[p] - zmin) / dz + G,
                              (yo[p] - ymin) / dy + G, (yn[p] - ymin) / dy + G, qw, qv)


@_dual
def esirkepov_2d_add(zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy, G, rel, Fz, Fy, Q2, work):
    """Add to Fz, Fy, Q2: the charge through z-faces (Fz[i,j]: face i+1/2 at node row j) and
    y-faces (Fy[i,j]: face j+1/2) during the step, and the out-of-plane moment sum q w v2 W at
    the nodes.  The arrays include G guard nodes, which must hold the whole move.

    work: (chunks, 3, NZ, NY) private buffers of the parallel deposit; one chunk writes
    directly into Fz, Fy, Q2.  Only the rows that a chunk touches are cleared and summed."""
    ic2 = INV_C2 if rel else 0.0
    nchunk = work.shape[0]
    first, last = np.zeros(nchunk, np.int64), np.full(nchunk, -1)
    for k in prange(nchunk):
        p0, p1 = k * n // nchunk, (k + 1) * n // nchunk
        if nchunk == 1:
            _add_moves_2d(Fz, Fy, Q2, p0, p1, zo, yo, zn, yn, u0, u1, u2, w, q, zmin, ymin, dz, dy, G, ic2)
        elif p1 > p0:
            lo = hi = zo[p0]
            for p in range(p0, p1):
                lo, hi = min(lo, zo[p], zn[p]), max(hi, zo[p], zn[p])
            first[k], last[k] = int((lo - zmin) / dz + G), int((hi - zmin) / dz + G) + 2
            for c in range(3):
                work[k, c, first[k]:last[k] + 1] = 0.0
            _add_moves_2d(work[k, 0], work[k, 1], work[k, 2], p0, p1, zo, yo, zn, yn, u0, u1, u2, w, q,
                          zmin, ymin, dz, dy, G, ic2)
    if nchunk > 1:
        for i in prange(first.min(), last.max() + 1):
            for k in range(nchunk):
                if first[k] <= i <= last[k]:
                    for j in range(Fz.shape[1]):
                        Fz[i, j] += work[k, 0, i, j]
                        Fy[i, j] += work[k, 1, i, j]
                        Q2[i, j] += work[k, 2, i, j]


class _Esirkepov2D:
    """``esirkepov_2d_add`` into new arrays: (Fz, Fy, Q2)."""

    def __init__(self, add):
        self.add = add

    def __call__(self, zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy, NZ, NY, G, nchunk, rel):
        out = [np.zeros((NZ, NY)) for _ in range(3)]
        self.add(zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy, G, rel, *out,
                 np.empty((nchunk, 3, NZ, NY)))
        return tuple(out)


esirkepov_2d = _Esirkepov2D(esirkepov_2d_add)
esirkepov_2d.serial = _Esirkepov2D(esirkepov_2d_add.serial)


# ============================================================================
#  Particle boundary conditions
# ============================================================================
@njit(cache=True, nogil=True, parallel=True)
def boundary_1d(z, u0, n, zmin, zmax, bc_lo, bc_hi, wrap, flag):
    """bc: 0 absorb, 1 reflect, 2 periodic.  flag: 0 keep, 1 z_min, 2 z_max."""
    L = zmax - zmin
    for p in prange(n):
        f = 0
        zz = z[p]
        if zz < zmin:
            if bc_lo == 2:
                if wrap:
                    z[p] = zz + L * math.ceil((zmin - zz) / L)
            elif bc_lo == 1:
                z[p] = 2 * zmin - zz
                u0[p] = -u0[p]
            else:
                f = 1
        elif zz >= zmax:
            if bc_hi == 2:
                if wrap:
                    z[p] = zz - L * (1 + math.floor((zz - zmax) / L))
            elif bc_hi == 1:
                z[p] = 2 * zmax - zz
                u0[p] = -u0[p]
                if z[p] >= zmax:
                    z[p] = zmax - 1e-12 * L
            else:
                f = 2
        flag[p] = f


@njit(cache=True, nogil=True, parallel=True)
def boundary_2d(z, y, u0, u1, n, zmin, zmax, ymin, ymax, bc, wrap, cell_obj, dz, dy, nz, ny,
                has_obj, flag):
    """bc[4] for (z_min, z_max, y_min, y_max): 0 absorb, 1 reflect, 2 periodic, 3 axis.
    flag: 0 keep, 1..4 boundary side, 10+k absorbed by object k."""
    Lz = zmax - zmin
    Ly = ymax - ymin
    for p in prange(n):
        f = 0
        zz = z[p]
        if zz < zmin:
            if bc[0] == 2:
                if wrap:
                    z[p] = zz + Lz * math.ceil((zmin - zz) / Lz)
            elif bc[0] == 1:
                z[p] = 2 * zmin - zz
                u0[p] = -u0[p]
            else:
                f = 1
        elif zz >= zmax:
            if bc[1] == 2:
                if wrap:
                    z[p] = zz - Lz * (1 + math.floor((zz - zmax) / Lz))
            elif bc[1] == 1:
                z[p] = 2 * zmax - zz
                u0[p] = -u0[p]
                if z[p] >= zmax:
                    z[p] = zmax - 1e-12 * Lz
            else:
                f = 2
        if f == 0:
            yy = y[p]
            if yy < ymin:
                if bc[2] == 2:
                    if wrap:
                        y[p] = yy + Ly * math.ceil((ymin - yy) / Ly)
                elif bc[2] == 1 or bc[2] == 3:
                    y[p] = 2 * ymin - yy
                    u1[p] = -u1[p]
                else:
                    f = 3
            elif yy >= ymax:
                if bc[3] == 2:
                    if wrap:
                        y[p] = yy - Ly * (1 + math.floor((yy - ymax) / Ly))
                elif bc[3] == 1:
                    y[p] = 2 * ymax - yy
                    u1[p] = -u1[p]
                    if y[p] >= ymax:
                        y[p] = ymax - 1e-12 * Ly
                else:
                    f = 4
        if f == 0 and has_obj:
            i = int((z[p] - zmin) / dz)
            j = int((y[p] - ymin) / dy)
            if i >= 0 and i < nz and j >= 0 and j < ny:
                k = cell_obj[i, j]
                if k >= 0:
                    f = 10 + k
        flag[p] = f


@njit(cache=True, nogil=True)
def clip_to_box_2d(zo, yo, zn, yn, flag, n, zmin, zmax, ymin, ymax):
    """For particles leaving through a boundary, move the end point onto the boundary
    (for charge-conserving current deposition before removal)."""
    for p in range(n):
        f = flag[p]
        if f < 1 or f > 4:
            continue
        dzp = zn[p] - zo[p]
        dyp = yn[p] - yo[p]
        s = 1.0
        if zn[p] < zmin and dzp != 0.0:
            s = min(s, (zmin - zo[p]) / dzp)
        if zn[p] > zmax and dzp != 0.0:
            s = min(s, (zmax - zo[p]) / dzp)
        if yn[p] < ymin and dyp != 0.0:
            s = min(s, (ymin - yo[p]) / dyp)
        if yn[p] > ymax and dyp != 0.0:
            s = min(s, (ymax - yo[p]) / dyp)
        s = max(0.0, min(1.0, s))
        zn[p] = min(max(zo[p] + s * dzp, zmin), zmax)
        yn[p] = min(max(yo[p] + s * dyp, ymin), ymax)


@njit(cache=True, nogil=True)
def clip_to_box_1d(zo, zn, flag, n, zmin, zmax):
    for p in range(n):
        if flag[p] == 1:
            zn[p] = zmin
        elif flag[p] == 2:
            zn[p] = zmax


@_dual
def wrap_periodic(x, n, xmin, xmax):
    L = xmax - xmin
    for p in prange(n):
        v = x[p]
        if v < xmin:
            x[p] = v + L * math.ceil((xmin - v) / L)
            if x[p] >= xmax:
                x[p] = xmin
        elif v >= xmax:
            x[p] = v - L * (1 + math.floor((v - xmax) / L))
            if x[p] < xmin:
                x[p] = xmin


@_dual
def kinetic_energy(u0, u1, u2, w, n, m, rel):
    tot = 0.0
    for p in prange(n):
        uu = u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]
        if rel:
            g = math.sqrt(1.0 + uu * INV_C2)
            tot += w[p] * m * uu / (g + 1.0)
        else:
            tot += w[p] * 0.5 * m * uu
    return tot
