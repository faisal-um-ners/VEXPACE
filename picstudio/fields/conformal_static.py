"""Electrostatics and surface fields on the cut cells of ``OpenConformal2D``.

The unknowns are potentials at the grid nodes in the vacuum.  Every grid edge carries the field
E = -(phi_b - phi_a) / (open length) through its dual face, the same edges and faces as the Maxwell
update, so Gauss's law of this solution is the discrete Gauss's law of the time-domain solver.
An edge that ends on a wall takes the voltage of the object there.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .. import constants as C


class ConformalStatics:
    """``maxwell``: only the edges that carry a Maxwell field (none along an absorbing box side)."""

    def __init__(self, yee, mats, maxwell=False):
        self.yee, self.g = yee, yee.g
        g, track = self.g, yee.wall_trajectory
        nz, ny = g.nz, g.ny
        self.objects = {k["object"]: n for n, k in enumerate(mats.conductors) if k["source"] == "object"}
        # nodes: conductor index, or -1 in the vacuum
        Z, Y = np.meshgrid(g.z, g.y, indexing="ij")
        node = -np.ones(g.shape, dtype=int)
        metal = track.shapely.intersects_xy(track.metal, Z, Y)
        for n, k in enumerate(mats.conductors):
            if k["source"] == "boundary":
                row = {"z_min": np.s_[0, :], "z_max": np.s_[-1, :],
                       "y_min": np.s_[:, 0], "y_max": np.s_[:, -1]}[k["side"]]
                node[row] = n
        if metal.any():
            node[metal] = [self.objects[k] for k in track.owner(np.c_[Z[metal], Y[metal]])]
        self.node = node
        two_pi = 2 * np.pi if g.rz else 1.0
        area0 = np.broadcast_to(np.asarray(yee.Az)[None, :], (nz, ny + 1)) * two_pi
        area1 = np.asarray(yee.Ay) * two_pi
        rows = []
        for comp, shape, area, eps in ((0, (nz, ny + 1), area0, yee.eps0_edge),
                                       (1, (nz + 1, ny), area1, yee.eps1_edge)):
            I, J = (v.ravel() for v in np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"))
            lo, hi = (g.z[I], g.z[I + 1]) if comp == 0 else (g.y[J], g.y[J + 1])
            lo, hi = lo.copy(), hi.copy()
            opened = np.ones(len(I), dtype=bool)
            cells = np.pad(track.area > 0, 1)
            # an edge exists where a cell on either side of it has vacuum up to it
            for q in np.flatnonzero(~self._regular(comp, shape).ravel()):
                i, j = I[q], J[q]
                span = track.openings.get((comp, i, j))
                if span is None:
                    beside = ((i, j - 1), (i, j)) if comp == 0 else ((i - 1, j), (i, j))
                    inside = [c for c in beside if 0 <= c[0] < nz and 0 <= c[1] < ny]
                    spans = [track._face_span(c, comp, i, j) if cells[c[0] + 1, c[1] + 1] else None
                             for c in inside]
                    span = (0., 0.) if None in spans else (max(s[0] for s in spans), min(s[1] for s in spans))
                if span[1] - span[0] <= 1e-12:
                    opened[q] = False
                    continue
                lo[q], hi[q] = span
            if maxwell:
                opened &= (yee.edge0, yee.edge1)[comp][I, J]
            if track.periodic[1 - comp]:        # the last row of a periodic axis repeats the first
                opened &= (J < ny) if comp == 0 else (I < nz)
            q = np.flatnonzero(opened)
            i, j = I[q], J[q]
            a, b = i * (ny + 1) + j, (i + 1 - comp) * (ny + 1) + j + comp
            rows.append((np.full(len(q), comp), i, j, a, b, lo[q], hi[q],
                         area[i, j], eps[i, j]))
        self.comp, self.i, self.j, self.a, self.b, self.lo, self.hi, self.face, self.eps = (
            np.concatenate(v) for v in zip(*rows))
        self.length = self.hi - self.lo
        # conductor at each end of an edge (-1: a free node)
        flat = node.ravel()
        start = np.where(self.comp == 0, g.z[self.i], g.y[self.j])
        stop = np.where(self.comp == 0, g.z[np.minimum(self.i + 1, nz)], g.y[np.minimum(self.j + 1, ny)])
        ends = []
        for where, corner, index in ((self.lo, start, self.a), (self.hi, stop, self.b)):
            cond = flat[index].copy()
            wall = abs(where - corner) > 1e-12
            if wall.any():
                p = self.point(where)[wall]
                cond[wall] = [self.objects[k] for k in track.owner(p)]
            ends.append(cond)
        self.end_a, self.end_b = ends
        same = np.arange(flat.size).reshape(g.shape)
        if track.periodic[0]:
            same[-1, :] = same[0, :]
        if track.periodic[1]:
            same[:, -1] = same[:, 0]
        self.same = same.ravel()
        self.a, self.b = self.same[self.a], self.same[self.b]
        used = np.zeros(flat.size, dtype=bool)
        used[self.a[self.end_a < 0]] = True
        used[self.b[self.end_b < 0]] = True
        self.free = np.flatnonzero(used)
        number = np.full(flat.size, -1)
        number[self.free] = np.arange(len(self.free))
        self.na = np.where(self.end_a < 0, number[self.a], -1)
        self.nb = np.where(self.end_b < 0, number[self.b], -1)
        self.k = C.eps0 * self.eps * self.face / self.length
        fa, fb = self.na >= 0, self.nb >= 0
        both = fa & fb
        r = np.r_[self.na[fa], self.nb[fb], self.na[both], self.nb[both]]
        s = np.r_[self.na[fa], self.nb[fb], self.nb[both], self.na[both]]
        v = np.r_[self.k[fa], self.k[fb], -self.k[both], -self.k[both]]
        A = sparse.csc_matrix((v, (r, s)), shape=(len(self.free),) * 2)
        # regions that touch no conductor have a floating level: tie it down very weakly
        _, label = sparse.csgraph.connected_components(A, directed=False)
        tied = np.unique(np.r_[label[self.na[fa & ~fb]], label[self.nb[fb & ~fa]]])
        loose = ~np.isin(label, tied)
        if loose.any():
            A = A + sparse.diags(np.where(loose, 1e-12 * A.diagonal(), 0.0)).tocsc()
        self.solver = splu(A)

    def _regular(self, comp, shape):
        """Edges that are open over their whole length on both sides (no lookup needed)."""
        track, g = self.yee.wall_trajectory, self.g
        full = track.area > (1 - 1e-11) * g.dz * g.dy
        for cell in track.cut:
            full[cell] = False
        pad = np.pad(full, 1, constant_values=True)
        for axis in (0, 1):
            if track.periodic[axis]:
                p, f = np.moveaxis(pad, axis, 0), np.moveaxis(full, axis, 0)
                p[0, 1:-1], p[-1, 1:-1] = f[-1], f[0]
        ok = pad[1:-1, :-1] & pad[1:-1, 1:] if comp == 0 else pad[:-1, 1:-1] & pad[1:, 1:-1]
        return ok.reshape(shape)

    def point(self, where):
        g = self.g
        return np.where((self.comp == 0)[:, None], np.c_[where, g.y[np.minimum(self.j, g.ny)]],
                        np.c_[g.z[np.minimum(self.i, g.nz)], where])

    def solve(self, voltages=None, charge=None):
        """Edge fields (E0, E1) and nodal potential for conductor voltages and free node charges."""
        g = self.g
        V = np.r_[np.zeros(len(self.objects) + 8) if voltages is None else np.asarray(voltages, float), 0.0]
        rhs = np.zeros(len(self.free))
        if charge is not None:
            rhs += np.bincount(self.same, weights=charge.ravel(), minlength=len(self.same))[self.free]
        fa, fb = self.na >= 0, self.nb >= 0
        va, vb = np.where(fa, 0.0, V[self.end_a]), np.where(fb, 0.0, V[self.end_b])
        np.add.at(rhs, self.na[fa & ~fb], (self.k * vb)[fa & ~fb])
        np.add.at(rhs, self.nb[fb & ~fa], (self.k * va)[fb & ~fa])
        x = self.solver.solve(rhs) if len(rhs) else rhs
        pa = np.where(fa, x[self.na] if len(x) else 0.0, va)
        pb = np.where(fb, x[self.nb] if len(x) else 0.0, vb)
        field = (pa - pb) / self.length
        out = np.zeros((g.nz, g.ny + 1)), np.zeros((g.nz + 1, g.ny))
        for comp in (0, 1):
            m = self.comp == comp
            out[comp][self.i[m], self.j[m]] = field[m]
        periodic = self.yee.wall_trajectory.periodic
        if periodic[0]:
            out[1][-1, :] = out[1][0, :]
        if periodic[1]:
            out[0][:, -1] = out[0][:, 0]
        phi = np.where(self.node.ravel() >= 0, V[self.node.ravel()], 0.0)
        phi[self.free] = x
        phi = phi[self.same]
        return out[0], out[1], phi.reshape(g.shape)

    def on_edges(self, E0, E1):
        """Values of two edge fields on the edges of this solution."""
        E = np.empty(len(self.comp))
        m = self.comp == 0
        E[m], E[~m] = E0[self.i[m], self.j[m]], E1[self.i[~m], self.j[~m]]
        return E

    def flux_from(self, conductor, E0, E1):
        """Total electric flux (times eps) that leaves one conductor: its induced charge."""
        q = C.eps0 * self.eps * self.face * self.on_edges(E0, E1)
        return q[self.end_a == conductor].sum() - q[self.end_b == conductor].sum()


class ConformalCircuit:
    """Ideal voltage sources on the conductors, as ``circuit.ConductorCircuit``: after every field
    update the electrostatic field of the floating potentials p = C^-1 dQ is removed, with
    dQ_k = <E, E_k>, C_kj = <E_k, E_j> and <,> the electric energy product of the open edges."""

    def __init__(self, yee, mats):
        self.yee = yee
        s = self.s = ConformalStatics(yee, mats, maxwell=True)
        group = self._groups(mats)
        fields, products = [], []
        self.weight = C.eps0 * s.eps * s.face * s.length
        for k in range(group.max() + 1 if len(group) else 0):
            E0, E1, _ = s.solve((group == k).astype(float))
            fields.append((E0, E1))
            products.append(s.on_edges(E0, E1))
        self.fields, self.products = fields, np.array(products)
        self.active = bool(fields) and bool(np.any(self.products))
        if self.active:
            self.Cinv = np.linalg.pinv((self.products * self.weight) @ self.products.T, rcond=1e-10)

    def _groups(self, mats):
        """Conductors that touch at the same voltage act as one electrode."""
        track, g = self.yee.wall_trajectory, self.yee.g
        shapely = track.shapely
        lines = {"z_min": [[g.z_min, g.y_min], [g.z_min, g.y_max]], "z_max": [[g.z_max, g.y_min], [g.z_max, g.y_max]],
                 "y_min": [[g.z_min, g.y_min], [g.z_max, g.y_min]], "y_max": [[g.z_min, g.y_max], [g.z_max, g.y_max]]}
        region = dict(zip(track.metal_ids, track.metal_regions))
        shape = [shapely.LineString(lines[c["side"]]) if c["source"] == "boundary" else
                 region.get(c["object"], shapely.Polygon()) for c in mats.conductors]
        volt = [str(c.get("voltage", "0")).replace(" ", "") for c in mats.conductors]
        n = len(shape)
        touch = np.eye(n)
        for a in range(n):
            for b in range(a):
                touch[a, b] = volt[a] == volt[b] and shapely.distance(shape[a], shape[b]) < track.tol
        return sparse.csgraph.connected_components(sparse.csr_matrix(touch), directed=False)[1]

    def apply(self):
        y = self.yee
        p = self.Cinv @ (self.products @ (self.weight * self.s.on_edges(y.E0, y.E1)))
        for v, (E0, E1) in zip(p, self.fields):
            y.E0 -= v * E0
            y.E1 -= v * E1
        return p


class SurfaceField:
    """Normal field at true wall surfaces, from the grid edges that end on them.

    An edge that ends on a wall gives, after subtracting the free charge that sits on that wall
    node (Gauss's law over the end of the edge), the component of the surface field along the edge,
    E_c = E_n n_c.  E_n at a point is the least-squares fit to the edges within 1.5 cells."""

    def __init__(self, yee, statics):
        self.yee, self.s = yee, statics
        g, track, tables = yee.g, yee.wall_trajectory, yee.tables
        self.h = max(g.dz, g.dy)
        ids, extra = tables.node_ids(track.periodic)
        self.ids = ids
        self.size = g.shape[0] * g.shape[1] + len(extra)
        from scipy.spatial import cKDTree
        # wall pieces: true walls and conducting box sides
        seg, owner = self.pieces()
        a, b = seg[:, 0], seg[:, 1]
        d = b - a
        length = np.linalg.norm(d, axis=1)
        normal = np.c_[-d[:, 1], d[:, 0]] / length[:, None]
        # ends of edges on conductors, for edges of the Maxwell solver only
        s = statics
        keep0 = np.zeros(len(s.comp), dtype=bool)
        m = s.comp == 0
        keep0[m] = yee.edge0[s.i[m], s.j[m]]
        keep0[~m] = yee.edge1[s.i[~m], s.j[~m]]
        ends = []
        for where, cond, sign in ((s.lo, s.end_a, 1.0), (s.hi, s.end_b, -1.0)):
            q = np.flatnonzero(keep0 & (cond >= 0))
            ends.append((q, np.full(len(q), sign), s.point(where)[q]))
        q, sign, pos = (np.concatenate(v) for v in zip(*ends))
        comp = s.comp[q]
        # the wall piece at each end whose normal is best aligned with the edge
        mid = cKDTree((a + b) / 2)
        reach = length.max() / 2 + 1e-6 * self.h if len(length) else 0.0
        nc, nvec = np.zeros(len(q)), np.zeros((len(q), 2))
        for n, near in enumerate(mid.query_ball_point(pos, reach) if len(q) else ()):
            for k in near:
                t = np.clip(np.dot(pos[n] - a[k], d[k]) / length[k] ** 2, 0, 1)
                if np.linalg.norm(a[k] + t * d[k] - pos[n]) < 1e-7 * self.h:
                    v = sign[n] * normal[k, comp[n]]
                    if v > nc[n]:
                        nc[n], nvec[n] = v, normal[k]
        ok = nc > 1e-3
        self.q, self.sign, self.pos, self.nc, self.nvec = q[ok], sign[ok], pos[ok], nc[ok], nvec[ok]
        self.open_part = np.minimum(s.length[self.q] / np.where(s.comp[self.q] == 0, g.dz, g.dy), 1.0)
        # node of each end, and its share of the charge there
        i = np.clip(np.rint((self.pos[:, 0] - g.z_min) / g.dz).astype(int), 0, g.nz)
        j = np.clip(np.rint((self.pos[:, 1] - g.y_min) / g.dy).astype(int), 0, g.ny)
        on = (abs(self.pos[:, 0] - g.z[i]) < 1e-9 * self.h) & (abs(self.pos[:, 1] - g.y[j]) < 1e-9 * self.h)
        node = self.s.same[i * (g.ny + 1) + j]
        alone = np.ones(len(node), dtype=bool)
        if len(extra):
            dist, k = cKDTree(extra).query(self.pos)
            off = ~on & (dist < 1e-6 * self.h)
            node[off] = g.shape[0] * g.shape[1] + k[off]
            alone = on | off
        self.face = s.face[self.q]
        weight = self.face * self.nc
        total = np.bincount(node, weights=weight, minlength=self.size)
        rows, cols = np.arange(len(node))[alone], node[alone]
        vals = weight[alone] / total[cols]
        # corners inside a cell have no edge of their own: the nearest wall end takes their charge
        orphan = np.setdiff1d(np.arange(g.shape[0] * g.shape[1], self.size), node)
        if len(orphan) and len(node):
            _, k = cKDTree(self.pos).query(extra[orphan - g.shape[0] * g.shape[1]])
            rows, cols, vals = np.r_[rows, k], np.r_[cols, orphan], np.r_[vals, np.ones(len(orphan))]
        self.share = sparse.csr_matrix((vals / (C.eps0 * self.face[rows]), (rows, cols)),
                                       shape=(len(self.q), self.size))
        self.tree = cKDTree(self.pos) if len(self.pos) else None

    def pieces(self):
        """Wall pieces (n, 2, 2) with the vacuum on their left, and their owners: object index, or
        -1 ... -4 for the box sides z_min ... y_max."""
        yee, g, track = self.yee, self.yee.g, self.yee.wall_trajectory
        seg = [np.array(w) for cell in track.walls for w in track.walls[cell]]
        owner = [k for cell in track.walls for k in track.wall_owner[cell]]
        sides = {k: n for n, k in enumerate(("z_min", "z_max", "y_min", "y_max"))}
        s = self.s
        # box sides: the faces of the open cells along a conducting side
        for side, n in sides.items():
            if yee.bf[side] != "conductor":
                continue
            line = {"z_min": (1, 0), "z_max": (1, g.nz), "y_min": (0, 0), "y_max": (0, g.ny)}[side]
            for k in range(g.ny if line[0] else g.nz):
                cell = ((0 if n == 0 else g.nz - 1, k) if line[0] else (k, 0 if n == 2 else g.ny - 1))
                face = (line[1], k) if line[0] else (k, line[1])
                span = track._face_span(cell, line[0], *face)
                if span is None:
                    continue
                if line[0]:
                    p = np.array([[g.z[line[1]], span[0]], [g.z[line[1]], span[1]]])
                else:
                    p = np.array([[span[0], g.y[line[1]]], [span[1], g.y[line[1]]]])
                seg.append(p[::-1] if n in (0, 3) else p)
                owner.append(-1 - n)
        # faces of dielectrics and absorbers that look into the vacuum
        for cell, faces in track.faces.items():
            for (a, b), k in faces:
                d = b - a
                q = (a + b) / 2 + 1e-7 * self.h * np.array([-d[1], d[0]]) / np.linalg.norm(d)
                if track.index(q) == cell and track.contains(q[:1], q[1:])[0]:
                    seg.append(np.array([a, b]))
                    owner.append(k)
        return np.array(seg).reshape(-1, 2, 2), np.array(owner, dtype=int)

    def charge(self, species):
        """Free charge on the grid and wall nodes."""
        from ..particles.cut_kernels import node_charge
        t = self.yee.tables
        out = np.zeros(self.size)
        for sp in species:
            if sp.n:
                node_charge(sp.z, sp.y, sp.q * sp.w, *t.grid, t.args, self.ids, self.size, out)
        n = len(self.s.same)
        grid = np.bincount(self.s.same, weights=out[:n], minlength=n)
        out[:n] = grid
        return out

    def at(self, centers, normals):
        """Matrix that turns the end components into E_n at the given wall points."""
        rows, cols, vals = [], [], []
        near = self.tree.query_ball_point(centers, 1.5 * self.h)
        for n, k in enumerate(near):
            k = np.array(k, dtype=int)
            k = k[self.nvec[k] @ normals[n] > .5]
            if not len(k):
                _, k = self.tree.query(centers[n], k=min(4, len(self.pos)))
                k = np.atleast_1d(k)
                k = k[self.nvec[k] @ normals[n] > 0]
                if not len(k):
                    raise ValueError("An emitting wall piece has no grid edge next to it; refine the mesh.")
            w = 1 - np.linalg.norm(self.pos[k] - centers[n], axis=1) / (1.5 * self.h)
            w = np.maximum(w, 1e-3)
            rows += [n] * len(k)
            cols += list(k)
            vals += list(w * self.nc[k] / np.sum(w * self.nc[k] ** 2))
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(centers), len(self.q)))

    def components(self, charge=None):
        """Surface field component along every edge that ends on a wall (pointing off the wall)."""
        s, q = self.s, self.q
        E = s.on_edges(*self.yee.fields_on_edges())[q] * self.sign * s.eps[q]
        if charge is not None:
            E -= self.share @ charge
        return E
