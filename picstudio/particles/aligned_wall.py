"""Exact particle intersections with a nonconvex union of aligned metal cells."""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _clip_tracks(zo, yo, z, y, z0, y0, dz, dy, objects):
    nz, ny = objects.shape
    flags = np.zeros(len(z), dtype=np.int32)
    for p in range(len(z)):
        x, v = (zo[p] - z0) / dz, (yo[p] - y0) / dy
        i, j = math.floor(x), math.floor(v)
        if i < 0 or i >= nz or j < 0 or j >= ny or objects[i, j] >= 0:
            raise ValueError("A particle trajectory starts outside the aligned vacuum.")
        dx, dv = (z[p] - zo[p]) / dz, (y[p] - yo[p]) / dy
        ix, jy = math.floor((z[p] - z0) / dz), math.floor((y[p] - y0) / dy)
        if abs(dx) >= 1 or abs(dv) >= 1:
            raise ValueError("Aligned wall deposition requires motion under one cell per axis.")
        sx = 1 if dx > 0 else -1
        sy = 1 if dv > 0 else -1
        while i != ix or j != jy:
            tx = (i + (sx > 0) - x) / dx if i != ix else np.inf
            ty = (j + (sy > 0) - v) / dv if j != jy else np.inf
            t = min(tx, ty)
            if tx <= ty:
                i += sx
            if ty <= tx:
                j += sy
            if i < 0:
                flags[p] = 1
            elif i >= nz:
                flags[p] = 2
            elif j < 0:
                flags[p] = 3
            elif j >= ny:
                flags[p] = 4
            elif objects[i, j] >= 0:
                flags[p] = 10 + objects[i, j]
            if flags[p]:
                fraction = max(0.0, min(1.0, t))
                z[p] = zo[p] + fraction * (z[p] - zo[p])
                y[p] = yo[p] + fraction * (y[p] - yo[p])
                break
    return flags


class AlignedWall:
    """Use the same exact cell faces for Yee fields and particle collection."""

    def __init__(self, grid, mats, model):
        sim = model["simulation"]
        if (sim["geometry"], sim["solver"], sim["em_conductors"], sim["em_coupling"]) != (
                "2D-ZY", "electromagnetic", "pec only", "legacy"):
            raise ValueError("Aligned grating requires planar PEC/SIBC staggered electromagnetics.")
        if any(b["field"] not in ("absorbing", "conductor", "surface_impedance")
               or b["particles"] != "absorb" for b in model["boundaries"].values()):
            raise ValueError("Aligned grating requires absorbing particles at each outer boundary.")
        if any(o["material"] not in ("conductor", "surface_impedance")
               for o in model["objects"]):
            raise ValueError("Aligned grating requires PEC or surface-impedance metal objects.")
        if any(e["model"] != "beam" for e in model["emitters"]):
            raise ValueError("Aligned grating currently supports prescribed beam injection.")
        if model["diagnostics"].get("energy_enabled", False):
            raise ValueError("The legacy energy audit is unavailable for aligned wall collection.")
        exact = np.full((grid.nz, grid.ny), -1, dtype=np.int32)
        for index, shape in enumerate(mats.shapes):
            if shape.kind != "rectangle":
                raise ValueError("Aligned grating requires axis-aligned rectangles.")
            zlo, zhi, ylo, yhi = shape.p
            coordinates = np.array([(zlo-grid.z_min)/grid.dz, (zhi-grid.z_min)/grid.dz,
                                    (ylo-grid.y_min)/grid.dy, (yhi-grid.y_min)/grid.dy])
            cells = np.rint(coordinates).astype(int)
            if not np.allclose(coordinates, cells, rtol=0, atol=1e-8):
                raise ValueError("Aligned grating wall falls between Yee grid faces.")
            i, k, j, l = cells
            if not (0 <= i < k <= grid.nz and 0 <= j < l <= grid.ny):
                raise ValueError("Aligned grating rectangle lies outside the Yee domain.")
            exact[i:k, j:l] = index
        if not np.array_equal(exact, mats.cell_obj):
            raise ValueError("Yee and aligned particle wall masks disagree.")
        self.grid = grid
        self.objects = exact

    def clip(self, zo, yo, z, y):
        g = self.grid
        return _clip_tracks(zo, yo, z, y, g.z_min, g.y_min, g.dz, g.dy, self.objects)
