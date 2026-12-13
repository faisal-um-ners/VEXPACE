"""2D Yee solver whose fields live on the GPU between updates.

``GPUYee2D`` is :class:`picstudio.fields.fdtd.Yee2D` with the B/E updates,
the nodal average and the surface-impedance recursion run as CUDA kernels.
Its constructor, coefficients, masks and boundary handling are inherited
unchanged.

E0..E2, B0..B2 and J0..J2 are properties.  Each keeps a numpy copy and a
device copy and remembers which one is current:

* a kernel marks its outputs "device";
* reading an attribute from Python (sources, circuit clamp, emitters,
  diagnostics, snapshots, ...) first copies a "device" array back to the host
  and then treats the host copy as current, because the caller may change it
  in place;
* the next kernel uploads any array whose host copy is current.

So every other part of the code reads and writes these arrays exactly as with
the CPU solver.  The cost of an access is one transfer of that array; the hot
loop touches only J (host deposit) and the nodal fields.
"""
from __future__ import annotations

import numpy as np
from numba import cuda

from ..constants import eps0, mu0
from ..fields.fdtd import C2, Yee2D
from ..fields.surface_impedance import _WEIGHT, _coefficients
from . import kernels as G

_FIELDS = ("E0", "E1", "E2", "B0", "B1", "B2", "J0", "J1", "J2")
_HOST, _DEV, _BOTH = 0, 1, 2


def _prop(name):
    def get(self):
        st = self._state
        if st[name] == _DEV:
            self._dev[name].copy_to_host(self._host[name])
        st[name] = _HOST
        return self._host[name]

    def set_(self, value):
        value = np.ascontiguousarray(value, dtype=np.float64)
        old = self._host.get(name)
        if old is not None and old.shape == value.shape and value is not old:
            old[...] = value               # keep the host buffer (and its device twin) stable
            value = old
        self._host[name] = value
        if name in self._dev and self._dev[name].shape != value.shape:
            del self._dev[name]
        self._state[name] = _HOST

    return property(get, set_)


class GPUYee2D(Yee2D):
    for _n in _FIELDS:
        locals()[_n] = _prop(_n)
    del _n

    def __init__(self, grid, mats, boundaries):
        self._host, self._dev, self._state = {}, {}, {}
        super().__init__(grid, mats, boundaries)
        self._const = {k: cuda.to_device(np.ascontiguousarray(getattr(self, k), dtype=np.float64))
                       for k in ("er0", "er1", "er2", "m0", "m1", "m2", "r", "rh")}
        if self.macro:
            self._inv_mu = tuple(cuda.to_device(np.ascontiguousarray(x, dtype=np.float64))
                                 for x in self.inv_mu)
            self._h_work = tuple(cuda.device_array(x.shape) for x in (self.B0, self.B1, self.B2))
        self._coef_dt = None
        self._sibc = _DeviceSIBC(self) if self.surface_impedance is not None else None
        self._nodal_out = None

    # ------------------------------------------------------------------ transfers
    def device(self, name):
        """Device array of a field, uploaded if the host copy is current."""
        st = self._state[name]
        h = self._host[name]
        if name not in self._dev:
            self._dev[name] = cuda.to_device(h)
        elif st == _HOST:
            self._dev[name].copy_to_device(h)
        if st == _HOST:
            self._state[name] = _BOTH
        return self._dev[name]

    def _written(self, *names):
        for n in names:
            self._state[n] = _DEV

    def device_fields(self):
        return tuple(self.device(n) for n in ("E0", "E1", "E2", "B0", "B1", "B2"))

    def _dev_coef(self, dt):
        self._coef(dt)
        if self._coef_dt != dt:
            up = lambda pairs: [tuple(cuda.to_device(np.ascontiguousarray(x)) for x in ab)  # noqa: E731
                                for ab in pairs]
            self._dcE, self._dcB = up(self.cE), up(self.cB)
            self._coef_dt = dt

    # ------------------------------------------------------------------ current from the device
    def set_J_device(self, Fz, Fy, Q2, G_, dt):
        """Yee2D.set_J for device deposit buffers (non-periodic axes only).

        The divisors are built on the host with exactly the expressions of
        Yee2D.set_J, so J gets the same values; only the copies are skipped."""
        assert not (self.pz or self.py)
        if getattr(self, "_jden_dt", None) != dt:
            nz, ny = self.g.nz, self.g.ny
            if self.g.rz:
                d0 = np.broadcast_to(dt * 2 * np.pi * self.Az[None, :] * 1.0, (nz, ny + 1))
                d1 = dt * 2 * np.pi * self.Ay
            else:
                d0 = np.broadcast_to(dt * self.Az[None, :], (nz, ny + 1))
                d1 = dt * self.Ay
            self._jden = tuple(cuda.to_device(np.ascontiguousarray(d, dtype=np.float64))
                               for d in (d0, d1, self.vol))
            self._jden_dt = dt
        for name, F, den in zip(("J0", "J1", "J2"), (Fz, Fy, Q2), self._jden):
            J = self.device(name)
            G.add_scaled_window[G.grid2(*J.shape), G.TILE](J, F, G_, den)
            self._written(name)

    # ------------------------------------------------------------------ updates
    def zero_J(self):
        # Zero on the device; the host copy is refreshed only if something reads it.
        for n in ("J0", "J1", "J2"):
            if n not in self._dev:
                self.device(n)
            A = self._dev[n]
            G.zero2[G.grid2(*A.shape), G.TILE](A)
            self._state[n] = _DEV

    def half_B(self, dt):
        self._dev_coef(dt)
        g = self.g
        (a0, b0), (a1, b1), (a2, b2) = self._dcB
        E0, E1, E2, B0, B1, B2 = self.device_fields()
        G.b_update[G.grid2(g.nz + 1, g.ny + 1), G.TILE](
            E0, E1, E2, B0, B1, B2, a0, b0, a1, b1, a2, b2, g.dz, g.dy, bool(self.rz),
            self._const["r"], self._const["rh"], bool(g.on_axis))
        self._written("B0", "B1", "B2")

    def full_E(self, dt, axis_factor=3.0):
        self._dev_coef(dt)
        g = self.g
        (a0, b0), (a1, b1), (a2, b2) = self._dcE
        code = {"zero": 0, "periodic": 1, "pmc": 2}
        E0, E1, E2, B0, B1, B2 = self.device_fields()
        J0, J1, J2 = (self.device(n) for n in ("J0", "J1", "J2"))
        magnetic = (B0, B1, B2)
        if self.macro:
            for work, field, inv in zip(self._h_work, magnetic, self._inv_mu):
                G.multiply[G.grid2(*field.shape), G.TILE](field, inv, work)
            magnetic = self._h_work
        c = self._const
        G.e_update[G.grid2(g.nz + 1, g.ny + 1), G.TILE](
            E0, E1, E2, *magnetic, J0, J1, J2, a0, b0, a1, b1, a2, b2,
            c["er0"], c["er1"], c["er2"], c["m0"], c["m1"], c["m2"],
            g.dz, g.dy, bool(self.rz), c["r"], c["rh"], bool(g.on_axis), float(axis_factor),
            code[self.mz[0]], code[self.mz[1]], code[self.my[0]], code[self.my[1]],
            C2, 1.0 / eps0)
        if self._sibc is not None:
            self._sibc.apply(dt, E0, E1, E2, B0, B1, B2)
        if self.pz:
            for A in (E1, E2):
                G.copy_row[G.blocks(A.shape[1]), G.TPB](A, 0, A.shape[0] - 1)
        if self.py:
            for A in (E0, E2):
                G.copy_col[G.blocks(A.shape[0]), G.TPB](A, 0, A.shape[1] - 1)
        self._written("E0", "E1", "E2")

    def nodal(self, out):
        g = self.g
        if self._nodal_out is None or self._nodal_out.shape != out.shape:
            self._nodal_out = cuda.device_array(out.shape)
        G.nodal[G.grid2(g.nz + 1, g.ny + 1), G.TILE](
            *self.device_fields(), self._nodal_out, bool(self.pz), bool(self.py),
            bool(self.rz and g.on_axis))
        if out.flags.c_contiguous:
            self._nodal_out.copy_to_host(out)
        else:
            out[...] = self._nodal_out.copy_to_host()


class _DeviceSIBC:
    """Device copy of SurfaceImpedance2D: indices, normals and pole histories."""

    def __init__(self, yee):
        si = yee.surface_impedance
        self.nz, self.ny = si.nz, si.ny
        dev = lambda a, t=np.float64: cuda.to_device(np.ascontiguousarray(a, dtype=t))  # noqa: E731
        idx = lambda a: dev(a, np.int64)  # noqa: E731
        self.edges = []
        # E0 edges: H = -n_y B2[i, bj] / mu0
        i, j, ny, sigma, state = si.e0
        if len(i):
            bj = np.where(ny > 0, j, j - 1)
            self.edges.append(("E0", "B2", idx(i), idx(j), idx(i), idx(bj), dev(-ny),
                               dev(np.sqrt(mu0 / sigma)), dev(state[:-1]), dev(state[-1])))
        # E1 edges: H = n_z B2[bi, j] / mu0
        i, j, nz, sigma, state = si.e1
        if len(i):
            bi = np.where(nz > 0, i, i - 1)
            self.edges.append(("E1", "B2", idx(i), idx(j), idx(bi), idx(j), dev(nz),
                               dev(np.sqrt(mu0 / sigma)), dev(state[:-1]), dev(state[-1])))
        # E2 nodes: H = (n_y B0[i, bj] - n_z B1[bi, j]) / mu0
        self.node = None
        i, j, nz, ny, state = si.e2
        if len(i):
            bi = np.clip(np.where(nz >= 0, i, i - 1), 0, self.nz - 1)
            bj = np.clip(np.where(ny >= 0, j, j - 1), 0, self.ny - 1)
            self.node = (idx(i), idx(j), idx(i), idx(bj), idx(bi), idx(j), dev(ny), dev(nz),
                         dev(np.sqrt(mu0 / yee.surface_sigma[i, j])),
                         dev(state[:-1]), dev(state[-1]))
        self._dt = None

    def apply(self, dt, E0, E1, E2, B0, B1, B2):
        if self._dt != dt:
            decay, r = _coefficients(dt)
            self._decay = cuda.to_device(np.ascontiguousarray(decay[:, 0]))
            self._r = cuda.to_device(np.ascontiguousarray(r[:, 0]))
            self._w = cuda.to_device(np.ascontiguousarray(_WEIGHT))
            self._dt = dt
        E = {"E0": E0, "E1": E1}
        B = {"B2": B2}
        for (en, bn, ie, je, bi, bj, f, scale, low, prev) in self.edges:
            G.sibc_edge[G.blocks(ie.shape[0]), G.TPB](
                E[en], B[bn], ie, je, bi, bj, f, scale, low, prev, self._decay, self._r, self._w, mu0)
        if self.node is not None:
            ie, je, ai, aj, bi, bj, fa, fb, scale, low, prev = self.node
            G.sibc_node[G.blocks(ie.shape[0]), G.TPB](
                E2, B0, B1, ie, je, ai, aj, bi, bj, fa, fb, scale, low, prev,
                self._decay, self._r, self._w, mu0)
