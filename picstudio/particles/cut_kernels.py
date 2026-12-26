"""Compiled gather, charge deposit and wall hits for particles next to conformal walls.

The formulas are those of ``conformal_wall.WallTrajectory`` (bilinear shape in full cells, Whitney
forms on the triangles of a cut cell, routed along the sides of its vacuum polygon), with all
geometry looked up in the arrays that ``CutTables`` prepares.  Every side of a vacuum polygon is a
grid edge (type 0: E0, 1: E1) or a piece of wall (type 2).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

MAXT = 64           # crossings and candidates of one step are far fewer


class CutTables:
    """Array form of the cells next to a wall.  ``side(a, b, i, j)`` classifies one polygon side and
    returns (type, i, j, sign, voltage factor)."""

    def __init__(self, geometry, particle_cells, side):
        g = geometry.grid
        self.grid = (g.z, g.y, g.dz, g.dy)
        cells = [(int(i), int(j)) for i, j in zip(*np.nonzero((geometry.area > 0) & ~particle_cells))]
        self.map = np.full(geometry.area.shape, -2, dtype=np.int32)
        self.map[particle_cells] = -1
        shape = [geometry.cell(i, j) for i, j in cells]
        n = len(cells)
        width = max([4] + [len(p) for p, _ in shape])
        self.cells = np.array(cells, dtype=np.int64).reshape(-1, 2)
        self.points = np.zeros((n, width, 2))
        self.count = np.zeros(n, dtype=np.int64)
        self.full = np.zeros(n, dtype=np.bool_)
        self.tri = np.zeros((n, width, 3), dtype=np.int64)
        self.ntri = np.zeros(n, dtype=np.int64)
        self.kind = np.full((n, width), 2, dtype=np.int64)
        self.index = np.zeros((n, width, 2), dtype=np.int64)
        self.sign = np.zeros((n, width))
        self.volt = np.zeros((n, width))
        self.start = np.zeros(n + 1, dtype=np.int64)
        segments, normals, objects = [], [], []
        for k, ((i, j), (p, full)) in enumerate(zip(cells, shape)):
            m = len(p)
            self.map[i, j] = k
            self.points[k, :m], self.count[k], self.full[k] = p, m, full
            if not full:
                t = geometry.triangles(p)
                self.tri[k, :len(t)], self.ntri[k] = t, len(t)
            for s in range(m):
                kind, a, b, sign, volt = side(p[s], p[(s + 1) % m], i, j)
                self.kind[k, s], self.index[k, s] = kind, (a, b)
                self.sign[k, s], self.volt[k, s] = sign, volt
            for (a, b), obj in geometry.stops(i, j):
                d = b - a
                segments.append((a, b))
                normals.append(np.array([-d[1], d[0]]) / np.linalg.norm(d))     # vacuum on the left
                objects.append(obj)
            self.start[k + 1] = len(segments)
        self.segments = np.array(segments, dtype=float).reshape(-1, 2, 2)
        self.normals = np.array(normals, dtype=float).reshape(-1, 2)
        self.objects = np.array(objects, dtype=np.int64)
        self.args = (self.map, self.points, self.count, self.full, self.tri, self.ntri, self.kind,
                     self.index, self.sign, self.volt)
        self.walls = (self.start, self.segments)

    def node_ids(self, periodic=(False, False)):
        """Number the polygon corners: grid nodes keep their flat index, the others follow.
        Returns (ids per cell and corner, positions of the extra nodes)."""
        z, y, dz, dy = self.grid
        ids = np.full(self.kind.shape, -1, dtype=np.int64)
        used = np.arange(self.kind.shape[1])[None, :] < self.count[:, None]
        p = self.points[used].copy()
        for k, v in enumerate((z, y)):
            if periodic[k]:                     # both ends of a periodic axis are the same nodes
                p[abs(p[:, k] - v[-1]) < 1e-9 * min(dz, dy), k] = v[0]
        if not len(p):
            return ids, np.zeros((0, 2))
        i = np.clip(np.rint((p[:, 0] - z[0]) / dz).astype(int), 0, len(z) - 1)
        j = np.clip(np.rint((p[:, 1] - y[0]) / dy).astype(int), 0, len(y) - 1)
        tol = 1e-9 * min(dz, dy)
        on = (abs(p[:, 0] - z[i]) < tol) & (abs(p[:, 1] - y[j]) < tol)
        out = i * len(y) + j
        extra = p[~on]
        if len(extra):
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            from scipy.spatial import cKDTree
            pairs = cKDTree(extra).query_pairs(tol, output_type="ndarray")
            n = len(extra)
            _, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                       shape=(n, n)), directed=False)
            out[~on] = len(z) * len(y) + label
            first = np.unique(label, return_index=True)[1]
            extra = extra[first]
        ids[used] = out
        return ids, extra


@njit(cache=True, nogil=True, inline="always")
def _cell(p, grid, h):
    n = len(grid) - 1
    i = min(max(int(math.floor((p - grid[0]) / h)), 0), n - 1)
    while i > 0 and p < grid[i]:
        i -= 1
    while i < n - 1 and p >= grid[i + 1]:
        i += 1
    return i


@njit(cache=True, nogil=True)
def _weights(p, t, x, y):
    ax, ay = p[t[0], 0], p[t[0], 1]
    bx, by = p[t[1], 0] - ax, p[t[1], 1] - ay
    cx, cy = p[t[2], 0] - ax, p[t[2], 1] - ay
    det = bx * cy - cx * by
    if abs(det) < 1e-26:
        return 0.0, -1.0, 0.0, 0.0
    x, y = x - ax, y - ay
    w1 = (x * cy - cx * y) / det
    w2 = (bx * y - x * by) / det
    return det, 1.0 - w1 - w2, w1, w2


@njit(cache=True, nogil=True)
def _triangle(p, tri, nt, x, y):
    """Triangle that contains (x, y), or the closest one, and its smallest weight."""
    best, low = -1, -np.inf
    for q in range(nt):
        det, w0, w1, w2 = _weights(p, tri[q], x, y)
        if det == 0.0:
            continue
        m = min(w0, w1, w2)
        if m >= 0.0:
            return q, m
        if m > low:
            best, low = q, m
    return best, low


@njit(cache=True, nogil=True, parallel=True)
def gather(z, y, gz, gy, dz, dy, tables, E0, E1, wall_e, cell_id):
    """In-plane E at particles in cells next to a wall: (2, n) array and the number of failures."""
    cmap, points, count, full, tri, ntri, kind, index, sign, volt = tables
    out = np.zeros((2, len(z)))
    bad = np.zeros(len(z), dtype=np.int64)
    for q in prange(len(z)):
        i, j = _cell(z[q], gz, dz), _cell(y[q], gy, dy)
        k = cmap[i, j]
        if k == -2:
            bad[q] = 1
            continue
        u, v = (z[q] - gz[i]) / (gz[i + 1] - gz[i]), (y[q] - gy[j]) / (gy[j + 1] - gy[j])
        if k == -1:
            out[0, q] = (1 - v) * E0[i, j] + v * E0[i, j + 1]
            out[1, q] = (1 - u) * E1[i, j] + u * E1[i + 1, j]
            continue
        m = count[k]
        V = np.zeros(m)
        for s in range(m):
            a, b = index[k, s, 0], index[k, s, 1]
            if kind[k, s] == 0:
                V[s] = volt[k, s] * E0[a, b]
            elif kind[k, s] == 1:
                V[s] = volt[k, s] * E1[a, b]
            elif volt[k, s] != 0.0:
                V[s] = volt[k, s] * wall_e[cell_id[i, j]]
        if full[k]:
            out[0, q] = ((1 - v) * V[0] - v * V[2]) / dz
            out[1, q] = (-(1 - u) * V[3] + u * V[1]) / dy
            continue
        p = points[k]
        t, low = _triangle(p, tri[k], ntri[k], z[q], y[q])
        if t < 0 or low < -1e-6:
            bad[q] = 1
            continue
        t = tri[k, t]
        det, w0, w1, w2 = _weights(p, t, z[q], y[q])
        w = (w0, w1, w2)
        gx = np.empty(3)
        gw = np.empty(3)
        for r in range(3):
            a, b = t[(r + 1) % 3], t[(r + 2) % 3]
            gx[r] = (p[a, 1] - p[b, 1]) / det
            gw[r] = (p[b, 0] - p[a, 0]) / det
        ez = ey = 0.0
        for a, b in ((0, 1), (1, 2), (0, 2)):
            lo, hi, sg = t[a], t[b], 1.0
            if lo > hi:
                lo, hi, sg = hi, lo, -1.0
            if lo == 0 and hi == m - 1:
                U = -V[m - 1]
            else:
                U = 0.0
                for s in range(lo, hi):
                    U += V[s]
            ez += sg * U * (w[a] * gx[b] - w[b] * gx[a])
            ey += sg * U * (w[a] * gw[b] - w[b] * gw[a])
        out[0, q], out[1, q] = ez, ey
    return out, bad.sum()


@njit(cache=True, nogil=True)
def _hit(z0, y0, z1, y1, gz, gy, dz, dy, cmap, start, segments, ends):
    """First wall crossing of a track: (fraction or 2, segment or -side)."""
    dx, dv = z1 - z0, y1 - y0
    best, which = 2.0, 0
    ia, ib = _cell(z0, gz, dz), _cell(z1, gz, dz)
    ja, jb = _cell(y0, gy, dy), _cell(y1, gy, dy)
    for i in range(min(ia, ib), max(ia, ib) + 1):
        for j in range(min(ja, jb), max(ja, jb) + 1):
            k = cmap[i, j]
            if k < 0:
                continue
            for s in range(start[k], start[k + 1]):
                ax, ay = segments[s, 0, 0], segments[s, 0, 1]
                ex, ey = segments[s, 1, 0] - ax, segments[s, 1, 1] - ay
                den = dx * ey - dv * ex
                if den <= 0.0 or den * den <= 1e-28 * (dx * dx + dv * dv) * (ex * ex + ey * ey):
                    continue
                ax, ay = ax - z0, ay - y0
                t = (ax * ey - ay * ex) / den
                u = (ax * dv - ay * dx) / den
                if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9 and t < best:
                    best, which = t, s
    lo_z, hi_z, lo_y, hi_y = gz[0], gz[-1], gy[0], gy[-1]
    for side, out, t in ((1, z1 < lo_z, (lo_z - z0) / dx if dx != 0 else 2.0),
                         (2, z1 >= hi_z, (hi_z - z0) / dx if dx != 0 else 2.0),
                         (3, y1 < lo_y, (lo_y - y0) / dv if dv != 0 else 2.0),
                         (4, y1 >= hi_y, (hi_y - y0) / dv if dv != 0 else 2.0)):
        if out and not ends[side - 1] and t < best:
            best, which = t, -side
    if best <= 1.5:
        best = min(max(best, 0.0), 1.0)
    return best, which


@njit(cache=True, nogil=True)
def _cut_flux(p, m, tri, nt, a0, a1, b0, b1, q, F):
    """Whitney flux of a straight piece in a cut cell, routed along the polygon sides F."""
    covered = 0.0
    for r in range(nt):
        t = tri[r]
        det, u0, u1, u2 = _weights(p, t, a0, a1)
        if det == 0.0:
            continue
        _, v0, v1, v2 = _weights(p, t, b0, b1)
        lo, hi, skip = 0.0, 1.0, False
        for u, v in ((u0, v0), (u1, v1), (u2, v2)):
            c = v - u
            if c > 1e-14:
                lo = max(lo, -u / c)
            elif c < -1e-14:
                hi = min(hi, -u / c)
            elif u < -1e-9:
                skip = True
        if skip or hi - lo < 1e-10:
            continue
        covered += hi - lo
        L = (u0 + lo * (v0 - u0), u1 + lo * (v1 - u1), u2 + lo * (v2 - u2))
        R = (u0 + hi * (v0 - u0), u1 + hi * (v1 - u1), u2 + hi * (v2 - u2))
        _route(t, m, L, R, q, F)
    return covered


@njit(cache=True, nogil=True)
def _route(t, m, L, R, q, F):
    for a, b in ((0, 1), (1, 2), (0, 2)):
        c = q * (L[a] * R[b] - L[b] * R[a])
        i, j = t[a], t[b]
        if i > j:
            i, j, c = j, i, -c
        if i == 0 and j == m - 1:
            F[m - 1] -= c
        else:
            for s in range(i, j):
                F[s] += c


@njit(cache=True, nogil=True)
def deposit(zo, yo, z, y, qw, gz, gy, dz, dy, tables, walls, ends, Fz, Fy, G):
    """Move charges qw along straight tracks: clip z, y at the first wall and add the charge that
    crosses each grid face.  Returns (hit segment or -side, travelled fraction, failures); the
    segment is -9 for a particle that is still in flight.  ``ends``: box sides that are periodic."""
    cmap, points, count, full, tri, ntri, kind, index, sign, volt = tables
    start, segments = walls
    which = np.full(len(z), -9, dtype=np.int64)
    fraction = np.ones(len(z))
    bad = 0
    F = np.zeros(points.shape[1])
    ts = np.zeros(MAXT)
    small = 1e-6 * min(dz, dy)
    for n in range(len(z)):
        a0, a1 = zo[n], yo[n]
        t, s = _hit(a0, a1, z[n], y[n], gz, gy, dz, dy, cmap, start, segments, ends)
        if t <= 1.0:
            which[n], fraction[n] = s, t
            z[n], y[n] = a0 + t * (z[n] - a0), a1 + t * (y[n] - a1)
        d0, d1 = z[n] - a0, y[n] - a1
        nt = 0
        for d, a, grid, h in ((d0, a0, gz, dz), (d1, a1, gy, dy)):
            if d == 0.0:
                continue
            ca, cb = _cell(min(a, a + d), grid, h), _cell(max(a, a + d), grid, h)
            for c in range(ca, cb + 2):
                x = (grid[c] - a) / d
                if 1e-12 < x < 1.0 - 1e-12 and nt < MAXT - 2:
                    ts[nt] = x
                    nt += 1
        ts[nt] = 1.0
        order = np.sort(ts[:nt + 1])
        last = 0.0
        for x in order:
            if x - last <= 1e-12:
                continue
            p0, p1 = a0 + last * d0, a1 + last * d1
            r0, r1 = a0 + x * d0, a1 + x * d1
            last = x
            i, j = _cell((p0 + r0) / 2, gz, dz), _cell((p1 + r1) / 2, gy, dy)
            k = cmap[i, j]
            if k == -2:
                if math.hypot(r0 - p0, r1 - p1) > small:
                    bad += 1
                continue
            if k == -1 or full[k]:
                u0, u1 = (p0 - gz[i]) / dz, (p1 - gy[j]) / dy
                v0, v1 = (r0 - gz[i]) / dz, (r1 - gy[j]) / dy
                a, b = (u0 + v0) / 2, (u1 + v1) / 2
                f0, f1 = qw[n] * (v0 - u0), qw[n] * (v1 - u1)
                if k == -1:
                    Fz[G + i, G + j] += f0 * (1 - b)
                    Fz[G + i, G + j + 1] += f0 * b
                    Fy[G + i, G + j] += f1 * (1 - a)
                    Fy[G + i + 1, G + j] += f1 * a
                    continue
                F[0], F[2], F[3], F[1] = f0 * (1 - b), -f0 * b, -f1 * (1 - a), f1 * a
                m = 4
            else:
                m = count[k]
                F[:m] = 0.0
                cov = _cut_flux(points[k], m, tri[k], ntri[k], p0, p1, r0, r1, qw[n], F)
                if abs(cov - 1) > 1e-7:
                    # Tracks much shorter than a cell are lost in round-off: one triangle carries them.
                    F[:m] = 0.0
                    q, low = _triangle(points[k], tri[k], ntri[k], (p0 + r0) / 2, (p1 + r1) / 2)
                    if q < 0 or low < -1e-6 or (math.hypot(r0 - p0, r1 - p1) > small and abs(cov - 1) > 1e-4):
                        bad += 1
                        continue
                    _, l0, l1, l2 = _weights(points[k], tri[k, q], p0, p1)
                    _, h0, h1, h2 = _weights(points[k], tri[k, q], r0, r1)
                    _route(tri[k, q], m, (l0, l1, l2), (h0, h1, h2), qw[n], F)
            for s in range(m):
                if kind[k, s] == 0:
                    Fz[G + index[k, s, 0], G + index[k, s, 1]] += sign[k, s] * F[s]
                elif kind[k, s] == 1:
                    Fy[G + index[k, s, 0], G + index[k, s, 1]] += sign[k, s] * F[s]
    return which, fraction, bad


@njit(cache=True, nogil=True)
def node_charge(z, y, qw, gz, gy, dz, dy, tables, ids, size, out):
    """Add the charge that the deposit attributes to every grid and wall node."""
    cmap, points, count, full, tri, ntri, kind, index, sign, volt = tables
    ny = len(gy)
    for n in range(len(z)):
        i, j = _cell(z[n], gz, dz), _cell(y[n], gy, dy)
        k = cmap[i, j]
        if k == -2:
            continue
        if k == -1 or full[k]:
            u, v = (z[n] - gz[i]) / dz, (y[n] - gy[j]) / dy
            c = i * ny + j
            out[c] += qw[n] * (1 - u) * (1 - v)
            out[c + 1] += qw[n] * (1 - u) * v
            out[c + ny] += qw[n] * u * (1 - v)
            out[c + ny + 1] += qw[n] * u * v
            continue
        q, _ = _triangle(points[k], tri[k], ntri[k], z[n], y[n])
        if q < 0:
            continue
        _, w0, w1, w2 = _weights(points[k], tri[k, q], z[n], y[n])
        out[ids[k, tri[k, q, 0]]] += qw[n] * w0
        out[ids[k, tri[k, q, 1]]] += qw[n] * w1
        out[ids[k, tri[k, q, 2]]] += qw[n] * w2
