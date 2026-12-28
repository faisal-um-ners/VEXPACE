"""Causal good-conductor impedance on exposed staircased 2D-ZY metal faces.

For the exp(-i omega t) convention, Z(s)=sqrt(mu0/sigma)*sqrt(s), s=-i omega.
The positive-real diffusive representation is
sqrt(s) = (1/pi) integral_0^infinity [s/(s+lambda)] d lambda/sqrt(lambda).
Each pole stores a low-pass history of the local tangential H; no copper
volume cells or complex-valued time-domain fields are introduced.

``open_conformal`` uses the same recursion on cut cells, in ZY and RZ.  See also docs/METHODS.md section 1.
"""
from __future__ import annotations

import numpy as np
from functools import lru_cache

from ..constants import mu0

_LAM = np.geomspace(2 * np.pi * 1e7, 2 * np.pi * 1e16, 40)
_WEIGHT = np.sqrt(_LAM) * np.log(_LAM[1] / _LAM[0]) / np.pi


@lru_cache(maxsize=8)
def _coefficients(dt):
    L = _LAM[:, None] * dt
    decay = np.exp(-L)
    return decay, -np.expm1(-L) / L


class SurfaceImpedance2D:
    def __init__(self, mats, boundaries):
        sigma = mats.surface_sigma_node
        metal = mats.node_cond >= 0
        cell = metal[:-1, :-1] & metal[1:, :-1] & metal[:-1, 1:] & metal[1:, 1:]
        # The domain exterior is metal only on a selected SIBC side.
        solid = np.pad(cell, 1)
        for side, sl in (("z_min", (0, slice(1, -1))), ("z_max", (-1, slice(1, -1))),
                         ("y_min", (slice(1, -1), 0)), ("y_max", (slice(1, -1), -1))):
            if boundaries[side]["field"] == "surface_impedance":
                solid[sl] = True
        nz, ny = cell.shape
        # Stored normals point from metal to vacuum. The user's n in H x n
        # points from vacuum into metal, so the cross product uses -normal.
        # E0: z-directed edge.
        sy = solid[1:-1, :-1].astype(int) - solid[1:-1, 1:].astype(int)
        if boundaries["y_min"]["field"] != "surface_impedance":
            sy[:, 0] = 0
        if boundaries["y_max"]["field"] != "surface_impedance":
            sy[:, -1] = 0
        sig0 = np.minimum(sigma[:-1, :], sigma[1:, :])
        self.e0 = self._edge(sig0, sy, (nz, ny + 1))
        # E1: y-directed edge; n_z points from metal to vacuum.
        sz = solid[:-1, 1:-1].astype(int) - solid[1:, 1:-1].astype(int)
        if boundaries["z_min"]["field"] != "surface_impedance":
            sz[0, :] = 0
        if boundaries["z_max"]["field"] != "surface_impedance":
            sz[-1, :] = 0
        sig1 = np.minimum(sigma[:, :-1], sigma[:, 1:])
        self.e1 = self._edge(sig1, sz, (nz + 1, ny))
        # E2 is tangent to every in-plane wall; average adjoining face normals.
        nz_node = (solid[:-1, :-1].astype(int) + solid[:-1, 1:].astype(int)
                   - solid[1:, :-1].astype(int) - solid[1:, 1:].astype(int)) / 2
        ny_node = (solid[:-1, :-1].astype(int) + solid[1:, :-1].astype(int)
                   - solid[:-1, 1:].astype(int) - solid[1:, 1:].astype(int)) / 2
        if boundaries["z_min"]["field"] != "surface_impedance":
            nz_node[0, :] = 0
        if boundaries["z_max"]["field"] != "surface_impedance":
            nz_node[-1, :] = 0
        if boundaries["y_min"]["field"] != "surface_impedance":
            ny_node[:, 0] = 0
        if boundaries["y_max"]["field"] != "surface_impedance":
            ny_node[:, -1] = 0
        active = (sigma > 0) & metal & ((nz_node != 0) | (ny_node != 0))
        ii, jj = np.nonzero(active)
        self.e2 = (ii, jj, nz_node[active], ny_node[active], self._history(sigma[active]))
        self.nz, self.ny = nz, ny

    @staticmethod
    def _history(sigma):
        if not len(sigma):
            return None
        # 40 low-pass states plus the preceding H sample for linear-in-time forcing.
        return np.zeros((41, len(sigma)), dtype=float)

    def _edge(self, sigma, normal, shape):
        active = (sigma > 0) & (normal != 0)
        ii, jj = np.nonzero(active)
        return ii, jj, normal[active], sigma[active], self._history(sigma[active])

    @staticmethod
    def _response(h, sigma, state, dt):
        # Logarithmic midpoint quadrature of the diffusive integral. The range
        # covers the 100/200 GHz band with margin above the FDTD Nyquist scale.
        decay, r = _coefficients(dt)
        low = state[:-1]
        previous = state[-1]
        low *= decay
        low += (1 - r) * h[None, :] + (r - decay) * previous[None, :]
        previous[:] = h
        return np.sqrt(mu0 / sigma) * np.sum(_WEIGHT[:, None] * (h[None, :] - low), axis=0)

    def apply(self, yee, dt):
        i, j, ny, sigma, state = self.e0
        if len(i):
            bj = np.where(ny > 0, j, j - 1)
            h_cross = -ny * yee.B2[i, bj] / mu0
            yee.E0[i, j] = self._response(h_cross, sigma, state, dt)
        i, j, nz, sigma, state = self.e1
        if len(i):
            bi = np.where(nz > 0, i, i - 1)
            h_cross = nz * yee.B2[bi, j] / mu0
            yee.E1[i, j] = self._response(h_cross, sigma, state, dt)
        self.apply_te(yee,dt)

    def apply_te(self, yee, dt):
        """Apply the out-of-plane electric part of the surface condition."""
        i, j, nz, ny, state = self.e2
        if len(i):
            bi = np.clip(np.where(nz >= 0, i, i - 1), 0, self.nz - 1)
            bj = np.clip(np.where(ny >= 0, j, j - 1), 0, self.ny - 1)
            h_cross = (ny * yee.B0[i, bj] - nz * yee.B1[bi, j]) / mu0
            yee.E2[i, j] = self._response(h_cross, yee.surface_sigma[i, j], state, dt)
