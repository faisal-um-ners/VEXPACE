"""CUDA (numba.cuda) versions of the hot particle and Yee kernels.

Every kernel here is a line-for-line port of its CPU counterpart in
``picstudio.particles.kernels`` or ``picstudio.fields.fdtd_kernels``: the same
shape functions, pusher, Esirkepov deposit, Yee stencils and surface-impedance
recursion, in float64.  The particle pushers (Boris, Vay, Higuera-Cary) are not
re-typed at all: their Python source is taken from the CPU module and compiled
for the device, so the momentum update is literally the same code.

What differs from the CPU path is only the order of floating-point operations
where the CPU code sums private per-thread buffers and the GPU code uses atomic
adds (charge and current deposits).  Results agree to round-off, not bit for
bit, and atomic deposits are not bit-reproducible from run to run.

Import this module only after :func:`picstudio.gpu.available` returned True.
"""
from __future__ import annotations

import math
import types

import numpy as np
from numba import cuda, float64

from . import quiet
from ..fields import fdtd_kernels as FK
from ..particles import kernels as K

quiet()
INV_C2 = K.INV_C2
TPB = 256          # threads per block for particle kernels
TILE = (16, 16)    # threads per block for grid kernels


def _device(fn, **rebind):
    """Compile the Python source of a CPU ``@njit`` helper as a CUDA device function.

    ``rebind`` swaps names in the function's globals (the helpers it calls) for
    their device versions, so the source is reused without any change."""
    py = getattr(fn, "py_func", fn)
    glb = dict(py.__globals__)
    glb.update(rebind)
    f = types.FunctionType(py.__code__, glb, py.__name__, py.__defaults__, py.__closure__)
    return cuda.jit(device=True)(f)


_vay = _device(K._vay)
_higuera = _device(K._higuera)
_momentum = _device(K._momentum, _vay=_vay, _higuera=_higuera)
_node1 = _device(K._node1)
_cell0 = _device(K._cell0)
_g_lo = _device(FK._g_lo)
_g_hi = _device(FK._g_hi)


def blocks(n):
    return max(1, (n + TPB - 1) // TPB)


def grid2(nx, ny):
    return ((nx + TILE[0] - 1) // TILE[0], (ny + TILE[1] - 1) // TILE[1])


# ============================================================================
#  Field gathering (same formulas as K.gather_*)
# ============================================================================
@cuda.jit
def gather_nodal_1d(F, zl, n, nz, P):
    p = cuda.grid(1)
    if p < n:
        i, a = _node1(zl[p], nz)
        b = 1.0 - a
        for c in range(6):
            P[c, p] = b * F[c, i] + a * F[c, i + 1]


@cuda.jit
def gather_nodal_2d(F, zl, yl, n, nz, ny, P):
    p = cuda.grid(1)
    if p < n:
        i, a = _node1(zl[p], nz)
        j, b = _node1(yl[p], ny)
        w00 = (1.0 - a) * (1.0 - b)
        w10 = a * (1.0 - b)
        w01 = (1.0 - a) * b
        w11 = a * b
        for c in range(6):
            P[c, p] = (w00 * F[c, i, j] + w10 * F[c, i + 1, j] + w01 * F[c, i, j + 1]
                       + w11 * F[c, i + 1, j + 1])


@cuda.jit
def gather_ec_es_1d(phi, zl, hz, n, nz, P):
    p = cuda.grid(1)
    if p < n:
        i = _cell0(zl[p], nz)
        P[0, p] += -(phi[i + 1] - phi[i]) / hz[i]


@cuda.jit
def gather_ec_es_2d(phi, zl, yl, hz, hy, n, nz, ny, P):
    p = cuda.grid(1)
    if p < n:
        ic = _cell0(zl[p], nz)
        jc = _cell0(yl[p], ny)
        i, a = _node1(zl[p], nz)
        j, b = _node1(yl[p], ny)
        dz0 = (phi[ic + 1, j] - phi[ic, j]) / hz[ic]
        dz1 = (phi[ic + 1, j + 1] - phi[ic, j + 1]) / hz[ic]
        P[0, p] += -((1.0 - b) * dz0 + b * dz1)
        dy0 = (phi[i, jc + 1] - phi[i, jc]) / hy[jc]
        dy1 = (phi[i + 1, jc + 1] - phi[i + 1, jc]) / hy[jc]
        P[1, p] += -((1.0 - a) * dy0 + a * dy1)


@cuda.jit
def gather_ec_yee_1d(E0, E1, E2, B1, B2, zl, n, nz, P):
    p = cuda.grid(1)
    if p < n:
        ic = _cell0(zl[p], nz)
        i, a = _node1(zl[p], nz)
        P[0, p] += E0[ic]
        P[1, p] += (1.0 - a) * E1[i] + a * E1[i + 1]
        P[2, p] += (1.0 - a) * E2[i] + a * E2[i + 1]
        P[4, p] += B1[ic]
        P[5, p] += B2[ic]


@cuda.jit
def gather_ec_yee_2d(E0, E1, E2, B0, B1, B2, zl, yl, n, nz, ny, P):
    p = cuda.grid(1)
    if p < n:
        ic = _cell0(zl[p], nz)
        jc = _cell0(yl[p], ny)
        i, a = _node1(zl[p], nz)
        j, b = _node1(yl[p], ny)
        P[0, p] += (1.0 - b) * E0[ic, j] + b * E0[ic, j + 1]
        P[1, p] += (1.0 - a) * E1[i, jc] + a * E1[i + 1, jc]
        P[2, p] += ((1.0 - a) * (1.0 - b) * E2[i, j] + a * (1.0 - b) * E2[i + 1, j]
                    + (1.0 - a) * b * E2[i, j + 1] + a * b * E2[i + 1, j + 1])
        P[3, p] += (1.0 - a) * B0[i, jc] + a * B0[i + 1, jc]
        P[4, p] += (1.0 - b) * B1[ic, j] + b * B1[ic, j + 1]
        P[5, p] += B2[ic, jc]


# ============================================================================
#  Push (same as K.push_fields_*)
# ============================================================================
@cuda.jit
def push_fields_1d(z, u0, u1, u2, n, P, qm, dt, hand, ic2, pusher, move):
    p = cuda.grid(1)
    if p < n:
        a0, a1, a2 = _momentum(u0[p], u1[p], u2[p], P[0, p], P[1, p], P[2, p], P[3, p], P[4, p],
                               P[5, p], qm, dt, hand, ic2, pusher)
        u0[p] = a0
        u1[p] = a1
        u2[p] = a2
        if move:
            g = math.sqrt(1.0 + (a0 * a0 + a1 * a1 + a2 * a2) * ic2)
            z[p] += a0 / g * dt


@cuda.jit
def push_fields_2d(z, y, u0, u1, u2, n, P, qm, dt, hand, rz, ic2, pusher, move):
    p = cuda.grid(1)
    if p < n:
        a0, a1, a2 = _momentum(u0[p], u1[p], u2[p], P[0, p], P[1, p], P[2, p], P[3, p], P[4, p],
                               P[5, p], qm, dt, hand, ic2, pusher)
        if move:
            g = math.sqrt(1.0 + (a0 * a0 + a1 * a1 + a2 * a2) * ic2)
            z[p] += a0 / g * dt
            if rz:
                xx = y[p] + a1 / g * dt
                yy = a2 / g * dt
                rn = math.sqrt(xx * xx + yy * yy)
                if rn > 0.0:
                    cs = xx / rn
                    sn = yy / rn
                    ur = cs * a1 + sn * a2
                    ut = -sn * a1 + cs * a2
                    a1 = ur
                    a2 = ut
                y[p] = rn
            else:
                y[p] += a1 / g * dt
        u0[p] = a0
        u1[p] = a1
        u2[p] = a2


# ============================================================================
#  Charge deposit (same weights as K.deposit_*; atomics instead of private buffers)
# ============================================================================
@cuda.jit
def deposit_1d(z, w, n, q, zmin, dz, nz, out):
    p = cuda.grid(1)
    if p < n:
        fz = (z[p] - zmin) / dz
        i = int(fz)
        if i < 0:
            i = 0
        elif i > nz - 1:
            i = nz - 1
        a = fz - i
        qw = q * w[p]
        cuda.atomic.add(out, i, qw * (1.0 - a))
        cuda.atomic.add(out, i + 1, qw * a)


@cuda.jit
def deposit_2d(z, y, w, n, q, zmin, ymin, dz, dy, nz, ny, out):
    p = cuda.grid(1)
    if p < n:
        fz = (z[p] - zmin) / dz
        i = int(fz)
        if i < 0:
            i = 0
        elif i > nz - 1:
            i = nz - 1
        a = fz - i
        fy = (y[p] - ymin) / dy
        j = int(fy)
        if j < 0:
            j = 0
        elif j > ny - 1:
            j = ny - 1
        b = fy - j
        qw = q * w[p]
        cuda.atomic.add(out, (i, j), qw * (1.0 - a) * (1.0 - b))
        cuda.atomic.add(out, (i + 1, j), qw * a * (1.0 - b))
        cuda.atomic.add(out, (i, j + 1), qw * (1.0 - a) * b)
        cuda.atomic.add(out, (i + 1, j + 1), qw * a * b)


# ============================================================================
#  Esirkepov current deposit (same as K.esirkepov_*)
# ============================================================================
@cuda.jit(device=True, inline=True)
def _linear_shape(position, node):
    # Two-argument max can fail CUDA device-function typing in Numba.
    weight = 1.0 - abs(position - node)
    return weight if weight > 0.0 else 0.0


@cuda.jit
def esirkepov_1d(zo, zn, u0, u1, u2, w, n, q, zmin, dz, NZ, G, rel, Fz, Q1, Q2):
    p = cuda.grid(1)
    if p < n:
        S0 = cuda.local.array(4, float64)
        S1 = cuda.local.array(4, float64)
        xo = (zo[p] - zmin) / dz + G
        xn = (zn[p] - zmin) / dz + G
        i0 = int(math.floor(xo))
        for k in range(4):
            node = i0 - 1 + k
            S0[k] = _linear_shape(xo, node)
            S1[k] = _linear_shape(xn, node)
        qw = q * w[p]
        if rel:
            g = math.sqrt(1.0 + (u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]) * INV_C2)
        else:
            g = 1.0
        acc = 0.0
        for k in range(4):
            node = i0 - 1 + k
            if node < 0 or node >= NZ:
                continue
            acc -= qw * (S1[k] - S0[k])
            cuda.atomic.add(Fz, node, acc)
            sh = 0.5 * (S0[k] + S1[k])
            cuda.atomic.add(Q1, node, qw * u1[p] / g * sh)
            cuda.atomic.add(Q2, node, qw * u2[p] / g * sh)


@cuda.jit
def esirkepov_2d(zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy, NZ, NY, G, rel,
                 Fz, Fy, Q2):
    p = cuda.grid(1)
    if p < n:
        S0x = cuda.local.array(4, float64)
        S1x = cuda.local.array(4, float64)
        S0y = cuda.local.array(4, float64)
        S1y = cuda.local.array(4, float64)
        xo = (zo[p] - zmin) / dz + G
        xn = (zn[p] - zmin) / dz + G
        yo_ = (yo[p] - ymin) / dy + G
        yn_ = (yn[p] - ymin) / dy + G
        i0 = int(math.floor(xo))
        j0 = int(math.floor(yo_))
        for k in range(4):
            nd = i0 - 1 + k
            S0x[k] = _linear_shape(xo, nd)
            S1x[k] = _linear_shape(xn, nd)
            nd = j0 - 1 + k
            S0y[k] = _linear_shape(yo_, nd)
            S1y[k] = _linear_shape(yn_, nd)
        qw = q * w[p]
        if rel:
            g = math.sqrt(1.0 + (u0[p] * u0[p] + u1[p] * u1[p] + u2[p] * u2[p]) * INV_C2)
        else:
            g = 1.0
        v2 = u2[p] / g
        for l in range(4):
            jj = j0 - 1 + l
            if jj < 0 or jj >= NY:
                continue
            dSy = S1y[l] - S0y[l]
            acc = 0.0
            for k in range(4):
                ii = i0 - 1 + k
                dSx = S1x[k] - S0x[k]
                acc -= qw * dSx * (S0y[l] + 0.5 * dSy)
                if ii >= 0 and ii < NZ:
                    cuda.atomic.add(Fz, (ii, jj), acc)
        for k in range(4):
            ii = i0 - 1 + k
            if ii < 0 or ii >= NZ:
                continue
            dSx = S1x[k] - S0x[k]
            acc = 0.0
            for l in range(4):
                jj = j0 - 1 + l
                dSy = S1y[l] - S0y[l]
                acc -= qw * dSy * (S0x[k] + 0.5 * dSx)
                if jj >= 0 and jj < NY:
                    cuda.atomic.add(Fy, (ii, jj), acc)
        for k in range(4):
            ii = i0 - 1 + k
            if ii < 0 or ii >= NZ:
                continue
            dSx = S1x[k] - S0x[k]
            for l in range(4):
                jj = j0 - 1 + l
                if jj < 0 or jj >= NY:
                    continue
                dSy = S1y[l] - S0y[l]
                W = (S0x[k] * S0y[l] + 0.5 * dSx * S0y[l]
                     + 0.5 * S0x[k] * dSy + dSx * dSy / 3.0)
                cuda.atomic.add(Q2, (ii, jj), qw * v2 * W)


# ============================================================================
#  2D Yee updates (same per-point stencils as FK.b_update / e_update / nodal)
# ============================================================================
@cuda.jit
def b_update(E0, E1, E2, B0, B1, B2, a0, b0, a1, b1, a2, b2, dz, dy, rz, r, rh, on_axis):
    i, j = cuda.grid(2)
    nz = B2.shape[0]
    ny = B2.shape[1]
    if i > nz or j > ny:
        return
    if i < nz and j < ny:
        d0E1 = (E1[i + 1, j] - E1[i, j]) / dz
        d1E0 = (E0[i, j + 1] - E0[i, j]) / dy
        if rz:
            B2[i, j] = a2[i, j] * B2[i, j] + b2[i, j] * (d1E0 - d0E1)
        else:
            B2[i, j] = a2[i, j] * B2[i, j] + b2[i, j] * (d0E1 - d1E0)
    if i < nz:
        d0E2 = (E2[i + 1, j] - E2[i, j]) / dz
        if rz:
            if on_axis and j == 0:
                B1[i, j] = 0.0
            else:
                B1[i, j] = a1[i, j] * B1[i, j] + b1[i, j] * d0E2
        else:
            B1[i, j] = a1[i, j] * B1[i, j] - b1[i, j] * d0E2
    if j < ny:
        if rz:
            c0 = -(r[j + 1] * E2[i, j + 1] - r[j] * E2[i, j]) / (rh[j] * dy)
        else:
            c0 = (E2[i, j + 1] - E2[i, j]) / dy
        B0[i, j] = a0[i, j] * B0[i, j] + b0[i, j] * c0


@cuda.jit
def e_update(E0, E1, E2, B0, B1, B2, J0, J1, J2, a0, b0, a1, b1, a2, b2, er0, er1, er2,
             m0, m1, m2, dz, dy, rz, r, rh, on_axis, axis_factor, zlo, zhi, ylo, yhi, c2, inv_eps0):
    i, j = cuda.grid(2)
    nz = B2.shape[0]
    ny = B2.shape[1]
    if i > nz or j > ny:
        return
    if i < nz:
        if j < ny:
            Bu = B2[i, j]
        else:
            Bu = _g_hi(yhi, B2[i, 0], B2[i, ny - 1])
        if j > 0:
            Bd = B2[i, j - 1]
        else:
            Bd = _g_lo(ylo, B2[i, 0], B2[i, ny - 1])
        if rz:
            if on_axis and j == 0:
                curl = axis_factor * B2[i, 0] / dy
            else:
                ru = rh[j] if j < ny else rh[ny - 1] + dy
                rd = rh[j - 1] if j > 0 else rh[0] - dy
                curl = (ru * Bu - rd * Bd) / (r[j] * dy)
        else:
            curl = -(Bu - Bd) / dy
        E0[i, j] = m0[i, j] * (a0[i, j] * E0[i, j]
                               + b0[i, j] * (c2 * curl - J0[i, j] * inv_eps0) / er0[i, j])
    if j < ny:
        if i < nz:
            Bf = B2[i, j]
        else:
            Bf = _g_hi(zhi, B2[0, j], B2[nz - 1, j])
        if i > 0:
            Bb = B2[i - 1, j]
        else:
            Bb = _g_lo(zlo, B2[0, j], B2[nz - 1, j])
        curl = (Bf - Bb) / dz
        if rz:
            curl = -curl
        E1[i, j] = m1[i, j] * (a1[i, j] * E1[i, j]
                               + b1[i, j] * (c2 * curl - J1[i, j] * inv_eps0) / er1[i, j])
    if j < ny:
        B0u = B0[i, j]
    else:
        B0u = _g_hi(yhi, B0[i, 0], B0[i, ny - 1])
    if j > 0:
        B0d = B0[i, j - 1]
    else:
        B0d = _g_lo(ylo, B0[i, 0], B0[i, ny - 1])
    if i < nz:
        B1f = B1[i, j]
    else:
        B1f = _g_hi(zhi, B1[0, j], B1[nz - 1, j])
    if i > 0:
        B1b = B1[i - 1, j]
    else:
        B1b = _g_lo(zlo, B1[0, j], B1[nz - 1, j])
    if rz:
        curl = (B1f - B1b) / dz - (B0u - B0d) / dy
    else:
        curl = (B0u - B0d) / dy - (B1f - B1b) / dz
    E2[i, j] = m2[i, j] * (a2[i, j] * E2[i, j]
                           + b2[i, j] * (c2 * curl - J2[i, j] * inv_eps0) / er2[i, j])


@cuda.jit
def nodal(E0, E1, E2, B0, B1, B2, out, pz, py, rz_axis):
    i, j = cuda.grid(2)
    nz = B2.shape[0]
    ny = B2.shape[1]
    if i > nz or j > ny:
        return
    if i == 0:
        im = nz - 1 if pz else 0
        ip = 0
    elif i == nz:
        im = nz - 1
        ip = 0 if pz else nz - 1
    else:
        im = i - 1
        ip = i
    if j == 0:
        jm = ny - 1 if py else 0
        jp = 0
    elif j == ny:
        jm = ny - 1
        jp = 0 if py else ny - 1
    else:
        jm = j - 1
        jp = j
    out[0, i, j] = 0.5 * (E0[im, j] + E0[ip, j])
    out[1, i, j] = 0.5 * (E1[i, jm] + E1[i, jp])
    out[2, i, j] = E2[i, j]
    out[3, i, j] = 0.5 * (B0[i, jm] + B0[i, jp])
    out[4, i, j] = 0.5 * (B1[im, j] + B1[ip, j])
    out[5, i, j] = 0.25 * (B2[im, jm] + B2[ip, jm] + B2[im, jp] + B2[ip, jp])
    if rz_axis and j == 0:
        out[1, i, j] = 0.0
        out[4, i, j] = 0.0
        out[5, i, j] = 0.0


@cuda.jit
def multiply(a, b, out):
    """out = a * b elementwise (2D), as np.multiply."""
    i, j = cuda.grid(2)
    if i < out.shape[0] and j < out.shape[1]:
        out[i, j] = a[i, j] * b[i, j]


@cuda.jit
def copy_row(A, src, dst):
    """A[dst, :] = A[src, :]"""
    j = cuda.grid(1)
    if j < A.shape[1]:
        A[dst, j] = A[src, j]


@cuda.jit
def copy_col(A, src, dst):
    """A[:, dst] = A[:, src]"""
    i = cuda.grid(1)
    if i < A.shape[0]:
        A[i, dst] = A[i, src]


# ============================================================================
#  Surface impedance (same recursion as SurfaceImpedance2D._response)
# ============================================================================
@cuda.jit(device=True)
def _sibc_response(h, p, low, prev, decay, r, weight):
    npole = decay.shape[0]
    hp = prev[p]
    s = 0.0
    for k in range(npole):
        lk = low[k, p] * decay[k]
        lk = lk + ((1.0 - r[k]) * h + (r[k] - decay[k]) * hp)
        low[k, p] = lk
        s += weight[k] * (h - lk)
    prev[p] = h
    return s


@cuda.jit
def sibc_edge(E, B, ie, je, bi, bj, f, scale, low, prev, decay, r, weight, mu0):
    """E[ie, je] = Z * (f * B[bi, bj] / mu0)  for one family of SIBC edges."""
    p = cuda.grid(1)
    if p < ie.shape[0]:
        h = f[p] * B[bi[p], bj[p]] / mu0
        E[ie[p], je[p]] = scale[p] * _sibc_response(h, p, low, prev, decay, r, weight)


@cuda.jit
def sibc_node(E, Ba, Bb, ie, je, ai, aj, bi, bj, fa, fb, scale, low, prev, decay, r, weight,
              mu0):
    """E2 nodes: H = (fa * Ba[ai, aj] - fb * Bb[bi, bj]) / mu0."""
    p = cuda.grid(1)
    if p < ie.shape[0]:
        h = (fa[p] * Ba[ai[p], aj[p]] - fb[p] * Bb[bi[p], bj[p]]) / mu0
        E[ie[p], je[p]] = scale[p] * _sibc_response(h, p, low, prev, decay, r, weight)


# ============================================================================
#  Helpers for the device-resident step (same arithmetic as the host code)
# ============================================================================
@cuda.jit
def to_logical(x, x0, dx, n, out):
    """out = (x - x0) / dx, as Grid.lz/ly on a uniform axis."""
    p = cuda.grid(1)
    if p < n:
        out[p] = (x[p] - x0) / dx


@cuda.jit
def zero2(A):
    i, j = cuda.grid(2)
    if i < A.shape[0] and j < A.shape[1]:
        A[i, j] = 0.0


@cuda.jit
def add_scaled_window(J, F, G, den):
    """J[i, j] += F[G + i, G + j] / den[i, j]  (Yee2D.set_J, non-periodic axes)."""
    i, j = cuda.grid(2)
    if i < J.shape[0] and j < J.shape[1]:
        J[i, j] += F[G + i, G + j] / den[i, j]
