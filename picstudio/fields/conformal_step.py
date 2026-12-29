"""Fast field step of ``open_conformal``, and its compiled particle tests.

The Yee kernels update the whole grid once, with the edge masks and edge permittivities of the cut-cell mesh.  Only
the cells whose Faraday law differs from that of a full vacuum cell are then replaced: cut cells, merged cells and
cells at an impedance wall.  Results equal those of the general update in ``open_conformal`` to round-off; that one
remains for RZ, for fields on the box sides (periodic, symmetry) and for magnetic or conducting media.
"""
import numpy as np
from numba import njit, prange
from scipy import sparse
from .fdtd import Yee2D, _Absorber
from .surface_impedance import _coefficients


@njit(parallel=True, cache=True, nogil=True)
def check_J(J, edge):
    """Clear J on closed edges; returns max |J| and the largest value that was on a closed edge."""
    big = shut = 0.
    for i in prange(J.shape[0]):
        a = b = 0.
        for j in range(J.shape[1]):
            v = abs(J[i, j])
            a = max(a, v)
            if not edge[i, j]:
                b = max(b, v)
                J[i, j] = 0.
        big = max(big, a)
        shut = max(shut, b)
    return big, shut


@njit(cache=True, nogil=True)
def wall(old, new, low, W, decay, r, bbf, rate, geo, we):
    """Impedance wall of every cell; low: (cells, poles)."""
    for k in range(len(old)):
        drop = mem = wr = 0.
        for p in range(len(W)):
            drop += W[p]*(old[k]-low[k, p])
            m = decay[p]*low[k, p]+(r[p]-decay[p])*old[k]
            low[k, p] = m
            mem += W[p]*m
            wr += W[p]*r[p]
        f = bbf[k]*rate[k]/2
        n = (new[k]-f*(drop-mem))/(1+f*wr)
        new[k] = n
        s = 0.
        for p in range(len(W)):
            low[k, p] += (1-r[p])*n
            s += W[p]*(n-low[k, p])
        we[k] = -s*rate[k]*geo[k]


def usable(s):
    """Whether the cut-cell solver ``s`` can take the single pass."""
    return not (s.g.rz or len(s.x_i) or s.cell_mu is not None or s.edge_sigma is not None or s.macro)


def _prepare(s):
    """Coefficients of the Yee kernels, and the cells (``odd``) that are replaced after them."""
    g = s.g
    if s.edge_eps is not None:
        s.er0, s.er1 = np.ones_like(s.E0), np.ones_like(s.E1)
        s.er0[s.b_edge0], s.er1[s.b_edge1] = s.edge_eps[:s.n_e0], s.edge_eps[s.n_e0:]
    s.m0, s.m1 = s.b_edge0.astype(float), s.b_edge1.astype(float)
    length = s.electric_area/s.distance
    full = np.r_[np.full(s.n_e0, g.dz), np.full(len(length)-s.n_e0, g.dy)]
    odd = np.zeros(len(s.area), bool)
    part = abs(length/full-1) > 1e-12
    odd[s.a[part]] = odd[s.b[part]] = True
    odd |= (abs(s.area/(g.dz*g.dy)-1) > 1e-12) | (np.bincount(s.cell_ids) > 1)
    odd[s.wall_cells] = True
    s.odd = np.flatnonzero(odd)
    where = np.full(len(odd), -1)
    where[s.odd] = np.arange(len(s.odd))
    C = s.curl[s.odd].tocsr()
    used = np.unique(C.indices)
    s.odd_curl = C[:, used]
    i0, j0 = np.nonzero(s.b_edge0)
    i1, j1 = np.nonzero(s.b_edge1)
    k0, k1 = used[used < s.n_e0], used[used >= s.n_e0]-s.n_e0
    s.odd_e0, s.odd_e1 = (i0[k0], j0[k0]), (i1[k1], j1[k1])
    I, J = np.nonzero(s.active)
    m = odd[s.cell_ids]
    s.odd_cells, s.odd_back = (I[m], J[m]), where[s.cell_ids[m]]
    s.odd_b = np.bincount(s.odd_back, weights=(s._initial_area*s.B2[s.active])[m])/s.area[s.odd]
    s.odd_wall = where[s.wall_cells]
    if s.join is not None:                  # only the edges around merged cells
        G, back, solver, group, w = s.join
        touched = np.union1d(G.indices, np.flatnonzero(np.diff(back.indptr)))
        k0, k1 = touched[touched < s.n_e0], touched[touched >= s.n_e0]-s.n_e0
        s.near = G[:, touched].tocsr(), back[touched].tocsr(), solver, group, w, (i0[k0], j0[k0]), (i1[k1], j1[k1])
    s.low = np.ascontiguousarray(s.wall_state.T).copy()


def half_B(s, dt):
    if dt > s.dt_limit*(1+1e-12):
        raise ValueError("Open conformal step exceeds the cut-cell CFL bound.")
    if not hasattr(s, "odd"):
        _prepare(s)
    if s._conformal_dt != dt:
        s._conformal_dt = dt
        s.odd_ba, s.odd_bb = _Absorber.coeffs(s._b_rate[s.odd], dt/2)
        d, r = _coefficients(dt/2)
        s.pole = d.ravel(), r.ravel(), s.wall_weights.ravel().copy()
    Yee2D.half_B(s, dt)
    e = np.r_[s.E0[s.odd_e0], s.E1[s.odd_e1]]
    old, k = s.odd_b, s.odd_wall
    new = s.odd_ba*old+s.odd_bb*(s.odd_curl@e)/s.area[s.odd]
    if len(k):
        x, w, c = new[k], np.empty(len(k)), s.wall_cells
        d, r, W = s.pole
        wall(old[k], x, s.low, W, d, r, s.odd_bb[k], s.wall_rate, s.area[c]/s.perimeter[c], w)
        new[k] = x
        s.wall_e[c] = w
    s.odd_b = new
    s.B2[s.odd_cells] = new[s.odd_back]


def full_E(s, dt, axis_factor=3.0):
    Yee2D.full_E(s, dt, axis_factor)
    if s.te_impedance is not None:
        s.te_impedance.apply_te(s, dt)
    if s.join is not None:
        G, back, solver, group, w, e0, e1 = s.near
        e = np.r_[s.E0[e0], s.E1[e1]]
        e -= back@solver.solve(G@e+w*s.wall_e[group])
        s.E0[e0], s.E1[e1] = e[:len(e0[0])], e[len(e0[0]):]


def set_J(s, Fz, Fy, Q2, G, dt):
    Yee2D.set_J(s, Fz, Fy, Q2, G, dt)
    a, x = check_J(s.J0, s.edge0)
    b, y = check_J(s.J1, s.edge1)
    if max(x, y) > 1e-12*max(a, b, 1.):
        raise ValueError(f"Current {max(x, y):.6g} on a closed edge; scale {max(a, b, 1.):.6g}.")
    s.particle_current = True


@njit(cache=True, nogil=True, inline="always")
def _inside(z, y, z0, y0, dz, dy, cells):
    i, j = int(np.floor((z-z0)/dz)), int(np.floor((y-y0)/dy))
    return i, j, 0 <= i < cells.shape[0] and 0 <= j < cells.shape[1] and cells[i, j]


@njit(parallel=True, cache=True, nogil=True)
def interior(z, y, z0, y0, dz, dy, cells):
    """Whether particles are in regular cells."""
    out = np.empty(len(z), np.bool_)
    for k in prange(len(z)):
        out[k] = _inside(z[k], y[k], z0, y0, dz, dy, cells)[2]
    return out


@njit(parallel=True, cache=True, nogil=True)
def regular(zo, yo, z, y, z0, y0, dz, dy, cells):
    """Tracks of which every cell they can touch is regular."""
    out = np.empty(len(z), np.bool_)
    for k in prange(len(z)):
        i, j, a = _inside(zo[k], yo[k], z0, y0, dz, dy, cells)
        p, q, b = _inside(z[k], y[k], z0, y0, dz, dy, cells)
        ok = a and b
        if ok and i != p and j != q:
            ok = cells[i, q] and cells[p, j]
        out[k] = ok
    return out
