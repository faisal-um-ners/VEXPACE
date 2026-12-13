"""Host-side wrappers: the same call signatures as ``picstudio.particles.kernels``.

Each wrapper copies the particle arrays it needs to the device, runs the CUDA
port of the kernel, and copies the results back into the caller's numpy arrays
(or returns new numpy arrays, as the CPU kernel does).  The simulation loop,
emitters, boundaries and diagnostics therefore see exactly the arrays they saw
before.  Kernels that are not ported fall through to the CPU module.
"""
from __future__ import annotations

import numpy as np
from numba import cuda

from ..particles import kernels as CPU
from . import kernels as G


def _is_dev(a):
    return hasattr(a, "copy_to_host")      # numba device array (also in the simulator)


def _up(a, n=None):
    if _is_dev(a):
        return a
    a = a if n is None else a[:n]
    return cuda.to_device(np.ascontiguousarray(a, dtype=np.float64))


def _down(d, host, n):
    """Copy device vector ``d`` into the first ``n`` entries of ``host``."""
    view = host[:n]
    if view.flags.c_contiguous:
        d.copy_to_host(view)
    else:
        view[:] = d.copy_to_host()


class _Kernel:
    """Callable with a ``.serial`` twin, as ``Simulation._kern`` expects."""

    def __init__(self, fn):
        self.fn = fn
        self.serial = self

    def __call__(self, *a):
        return self.fn(*a)


class _Upload:
    """Device copy of a host grid that is re-sent only when its values changed.

    Comparing on the host is much cheaper than a PCIe copy; e.g. the static
    electrode/applied part of the gathered field is the same every step."""

    def __init__(self):
        self.host = None
        self.dev = None

    def __call__(self, a):
        a = np.ascontiguousarray(a, dtype=np.float64)
        if self.dev is not None and self.host.shape == a.shape and np.array_equal(self.host, a):
            return self.dev
        if self.dev is None or self.dev.shape != a.shape:
            self.dev = cuda.to_device(a)
        else:
            self.dev.copy_to_device(a)
        self.host = a.copy()
        return self.dev


class GPUBackend:
    def __init__(self):
        self._P = None          # (host P, device P) of the last gather
        self._grid = {}         # cached uploads of gathered grids, by role

    # ------------------------------------------------------------------ kernel set
    def kernels(self):
        """A drop-in for the CPU kernel module (unported names fall through)."""
        be = self

        class _Set:
            deposit_1d = _Kernel(be.deposit_1d)
            deposit_2d = _Kernel(be.deposit_2d)
            esirkepov_1d = _Kernel(be.esirkepov_1d)
            esirkepov_2d = _Kernel(be.esirkepov_2d)
            push_fields_1d = staticmethod(be.push_fields_1d)
            push_fields_2d = staticmethod(be.push_fields_2d)

            def __getattr__(self, name):
                return getattr(CPU, name)

        return _Set()

    # ------------------------------------------------------------------ gather
    def gather(self, dim, Fg, zl, yl, n, nz, ny, ec=None):
        """Nodal gather plus the optional energy-conserving part, as Simulation._gather.

        ``ec`` is None, ('es', phi, hz[, hy]) or ('yee', E0, E1, E2, B0, B1, B2) (B0 unused in 1D);
        the Yee arrays may already be device arrays.  Returns a host (6, n) array."""
        P = np.empty((6, n))
        if n == 0:
            return P
        dP = cuda.device_array((6, n))
        dz = _up(zl, n)
        bl = G.blocks(n)
        dF = self._cached("F", Fg)
        if dim == 1:
            G.gather_nodal_1d[bl, G.TPB](dF, dz, n, nz, dP)
        else:
            dy = _up(yl, n)
            G.gather_nodal_2d[bl, G.TPB](dF, dz, dy, n, nz, ny, dP)
        if ec is not None:
            kind = ec[0]
            arrs = [a if _is_dev(a) else self._cached(f"{kind}{k}", a) for k, a in enumerate(ec[1:])]
            if kind == "es":
                if dim == 1:
                    G.gather_ec_es_1d[bl, G.TPB](arrs[0], dz, arrs[1], n, nz, dP)
                else:
                    G.gather_ec_es_2d[bl, G.TPB](arrs[0], dz, dy, arrs[1], arrs[2], n, nz, ny, dP)
            elif dim == 1:
                E0, E1, E2, _B0, B1, B2 = arrs
                G.gather_ec_yee_1d[bl, G.TPB](E0, E1, E2, B1, B2, dz, n, nz, dP)
            else:
                G.gather_ec_yee_2d[bl, G.TPB](*arrs, dz, dy, n, nz, ny, dP)
        dP.copy_to_host(P)
        self._P = (P, dP)
        return P

    def _cached(self, role, a):
        if _is_dev(a):
            return a
        if role not in self._grid:
            self._grid[role] = _Upload()
        return self._grid[role](a)

    def _dev_P(self, P, n):
        # Reuse the device copy of the gather that produced this very host array.
        # Callers only read P between gather and push, so the copies are equal.
        if self._P is not None and self._P[0] is P and P.shape[1] == n:
            return self._P[1]
        return cuda.to_device(np.ascontiguousarray(P[:, :n]))

    # ------------------------------------------------------------------ fused gather + push
    def gather_push(self, dim, z, y, u0, u1, u2, n, zmin, ymin, dz, dy, nz, ny, Fg, ec,
                    qm, dt, hand, rz, ic2, pusher):
        """gather() followed by push_fields_*(move=True), with the particles copied to the
        device once and back once.  The logical coordinates are formed on the device with
        the same expression as Grid.lz/ly on a uniform mesh, so P is identical."""
        if n == 0:
            return
        d = [_up(a, n) for a in ((z, y, u0, u1, u2) if dim == 2 else (z, u0, u1, u2))]
        bl = G.blocks(n)
        dzl = cuda.device_array(n)
        G.to_logical[bl, G.TPB](d[0], zmin, dz, n, dzl)
        dP = cuda.device_array((6, n))
        dF = self._cached("F", Fg)
        if dim == 2:
            dyl = cuda.device_array(n)
            G.to_logical[bl, G.TPB](d[1], ymin, dy, n, dyl)
            G.gather_nodal_2d[bl, G.TPB](dF, dzl, dyl, n, nz, ny, dP)
        else:
            G.gather_nodal_1d[bl, G.TPB](dF, dzl, n, nz, dP)
        if ec is not None:
            kind = ec[0]
            arrs = [a if _is_dev(a) else self._cached(f"{kind}{k}", a) for k, a in enumerate(ec[1:])]
            if kind == "es":
                if dim == 1:
                    G.gather_ec_es_1d[bl, G.TPB](arrs[0], dzl, arrs[1], n, nz, dP)
                else:
                    G.gather_ec_es_2d[bl, G.TPB](arrs[0], dzl, dyl, arrs[1], arrs[2], n, nz, ny, dP)
            elif dim == 1:
                E0, E1, E2, _B0, B1, B2 = arrs
                G.gather_ec_yee_1d[bl, G.TPB](E0, E1, E2, B1, B2, dzl, n, nz, dP)
            else:
                G.gather_ec_yee_2d[bl, G.TPB](*arrs, dzl, dyl, n, nz, ny, dP)
        if dim == 2:
            G.push_fields_2d[bl, G.TPB](d[0], d[1], d[2], d[3], d[4], n, dP, qm, dt, hand, rz,
                                         ic2, pusher, True)
            hosts = (z, y, u0, u1, u2)
        else:
            G.push_fields_1d[bl, G.TPB](d[0], d[1], d[2], d[3], n, dP, qm, dt, hand, ic2, pusher, True)
            hosts = (z, u0, u1, u2)
        for dev, host in zip(d, hosts):
            _down(dev, host, n)

    # ------------------------------------------------------------------ device current
    def current_buffers(self, NZ, NY):
        """Zeroed device accumulators (Fz, Fy, Q2) for esirkepov_2d_into, reused per step."""
        b = getattr(self, "_jbuf", None)
        if b is None or b[0].shape != (NZ, NY):
            b = tuple(cuda.device_array((NZ, NY)) for _ in range(3))
            self._jbuf = b
        for A in b:
            G.zero2[G.grid2(NZ, NY), G.TILE](A)
        return b

    def esirkepov_2d_into(self, bufs, zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy,
                          NZ, NY, G_, rel):
        """Esirkepov deposit that adds into device buffers (no copy back to the host)."""
        if n == 0:
            return
        a = [_up(x, n) for x in (zo, yo, zn, yn, u0, u1, u2, w)]
        G.esirkepov_2d[G.blocks(n), G.TPB](*a, n, q, zmin, ymin, dz, dy, NZ, NY, G_, rel, *bufs)

    # ------------------------------------------------------------------ push
    def push_fields_1d(self, z, u0, u1, u2, n, P, qm, dt, hand, ic2, pusher, move):
        if n == 0:
            return
        d = [_up(a, n) for a in (z, u0, u1, u2)]
        G.push_fields_1d[G.blocks(n), G.TPB](d[0], d[1], d[2], d[3], n, self._dev_P(P, n),
                                              qm, dt, hand, ic2, pusher, move)
        for dev, host in zip(d[1:], (u0, u1, u2)):
            _down(dev, host, n)
        if move:
            _down(d[0], z, n)

    def push_fields_2d(self, z, y, u0, u1, u2, n, P, qm, dt, hand, rz, ic2, pusher, move):
        if n == 0:
            return
        d = [_up(a, n) for a in (z, y, u0, u1, u2)]
        G.push_fields_2d[G.blocks(n), G.TPB](d[0], d[1], d[2], d[3], d[4], n, self._dev_P(P, n),
                                              qm, dt, hand, rz, ic2, pusher, move)
        for dev, host in zip(d[2:], (u0, u1, u2)):
            _down(dev, host, n)
        if move:
            _down(d[0], z, n)
            _down(d[1], y, n)

    # ------------------------------------------------------------------ deposits
    def deposit_1d(self, z, w, n, q, zmin, dz, nz, nchunk=1):
        out = cuda.to_device(np.zeros(nz + 1))
        if n:
            G.deposit_1d[G.blocks(n), G.TPB](_up(z, n), _up(w, n), n, q, zmin, dz, nz, out)
        return out.copy_to_host()

    def deposit_2d(self, z, y, w, n, q, zmin, ymin, dz, dy, nz, ny, nchunk=1):
        out = cuda.to_device(np.zeros((nz + 1, ny + 1)))
        if n:
            G.deposit_2d[G.blocks(n), G.TPB](_up(z, n), _up(y, n), _up(w, n), n, q, zmin, ymin,
                                              dz, dy, nz, ny, out)
        return out.copy_to_host()

    def esirkepov_1d(self, zo, zn, u0, u1, u2, w, n, q, zmin, dz, NZ, G_, nchunk, rel):
        Fz, Q1, Q2 = (cuda.to_device(np.zeros(NZ)) for _ in range(3))
        if n:
            a = [_up(x, n) for x in (zo, zn, u0, u1, u2, w)]
            G.esirkepov_1d[G.blocks(n), G.TPB](*a, n, q, zmin, dz, NZ, G_, rel, Fz, Q1, Q2)
        return Fz.copy_to_host(), Q1.copy_to_host(), Q2.copy_to_host()

    def esirkepov_2d(self, zo, yo, zn, yn, u0, u1, u2, w, n, q, zmin, ymin, dz, dy, NZ, NY, G_,
                     nchunk, rel):
        Fz, Fy, Q2 = (cuda.to_device(np.zeros((NZ, NY))) for _ in range(3))
        if n:
            a = [_up(x, n) for x in (zo, yo, zn, yn, u0, u1, u2, w)]
            G.esirkepov_2d[G.blocks(n), G.TPB](*a, n, q, zmin, ymin, dz, dy, NZ, NY, G_, rel,
                                                Fz, Fy, Q2)
        return Fz.copy_to_host(), Fy.copy_to_host(), Q2.copy_to_host()
