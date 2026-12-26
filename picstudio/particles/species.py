"""Particle species container (structure of arrays with amortised growth)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .. import constants as C

_FIELDS = ("z", "y", "u0", "u1", "u2", "w")


@njit(cache=True, parallel=True)
def _compact(mask, n, arrays):
    """Stable in-place compaction of the first n entries of the arrays: keep where mask is True.
    Returns the number kept. Same order as numpy fancy indexing, without temporaries."""
    first = 0
    while first < n and mask[first]:     # entries before the first lost one stay where they are
        first += 1
    if first == n:
        return n
    kept = first
    for i in range(first, n):
        kept += mask[i]
    for m in prange(len(arrays)):
        a = arrays[m]
        k = first
        for i in range(first, n):
            a[k] = a[i]                  # overwritten by the next one when this one is lost
            k += mask[i]
    return kept


class Species:
    def __init__(self, spec: dict, ev, index: int = 0, capacity: int = 4096):
        self.spec = spec
        self.name = spec["name"]
        self.index = index
        preset = spec.get("preset", "custom")
        if preset in C.SPECIES_PRESETS and preset != "custom":
            qe, m = C.SPECIES_PRESETS[preset]
        else:
            qe, m = ev.num(spec.get("charge", -1)), ev.num(spec.get("mass", C.me))
        self.q = qe * C.e
        self.m = m
        self.qm = self.q / self.m
        self.beam_self_B = bool(spec.get("beam_self_B", False))
        self.z_only = spec.get("motion", "full") == "z_only"
        self.y_only = spec.get("motion", "full") == "y_only"     # infinite B along y: motion along y only
        self.n = 0
        self._cap = 0
        self._diagnostic_arrays = None
        for f in _FIELDS:
            setattr(self, "_" + f, np.zeros(0))
        self._grow(capacity)

    # ------------------------------------------------------------------
    def _grow(self, need):
        cap = max(need, int(self._cap * 1.5) + 16)
        for f in _FIELDS:
            old = getattr(self, "_" + f)
            new = np.zeros(cap)
            new[: self.n] = old[: self.n]
            setattr(self, "_" + f, new)
        if self._diagnostic_arrays is not None:
            for f, old in self._diagnostic_arrays.items():
                new = np.zeros(cap, dtype=old.dtype)
                new[:self.n] = old[:self.n]
                self._diagnostic_arrays[f] = new
        self._cap = cap

    def add(self, z, y, u0, u1, u2, w):
        k = len(z)
        if k == 0:
            return
        if self.n + k > self._cap:
            self._grow(self.n + k)
        s = slice(self.n, self.n + k)
        self._z[s] = z
        self._y[s] = y
        self._u0[s] = u0
        self._u1[s] = u1
        self._u2[s] = u2
        self._w[s] = w
        if self._diagnostic_arrays is not None:
            if self._diagnostic_next + k >= 2**40:
                raise OverflowError("Diagnostic particle ID counter exhausted")
            self._diagnostic_arrays['id'][s] = self._diagnostic_prefix + np.arange(
                self._diagnostic_next, self._diagnostic_next+k, dtype=np.uint64)
            self._diagnostic_next += k
            for f in ('work_total', 'work_dc', 'work_rf', 'work_rf_direct'):
                if f in self._diagnostic_arrays:
                    self._diagnostic_arrays[f][s] = 0.
            if 'rf_valid_since' in self._diagnostic_arrays:
                self._diagnostic_arrays['rf_valid_since'][s] = np.nan
        self.n += k

    def keep(self, mask):
        """Keep particles where mask (length n) is True (stable compaction)."""
        n = self.n
        mask = np.ascontiguousarray(mask[:n], dtype=np.bool_)
        if self._diagnostic_arrays is not None:
            if mask.all():
                return
            idx = np.nonzero(mask)[0]
            for a in self._diagnostic_arrays.values():
                a[:len(idx)] = a[:n][idx]
        self.n = _compact(mask, n, (self._z, self._y, self._u0, self._u1, self._u2, self._w))

    def enable_energy_tracking(self, rank=0, direct_rf=False):
        """Optional identities/work arrays; never consumes the simulation RNG."""
        if self._diagnostic_arrays is not None:
            if direct_rf and 'work_rf_direct' not in self._diagnostic_arrays:
                self._diagnostic_arrays['work_rf_direct'] = np.zeros(self._cap)
                self._diagnostic_arrays['rf_valid_since'] = np.full(self._cap, np.nan)
            return
        if self.index >= 256 or rank >= 65536 or rank < 0:
            raise ValueError("Diagnostic IDs support <256 species and <65536 ranks")
        self._diagnostic_prefix = np.uint64((self.index << 56) | (rank << 40))
        self._diagnostic_next = self.n
        self._diagnostic_arrays = {'id': np.zeros(self._cap, dtype=np.uint64)}
        self._diagnostic_arrays['id'][:self.n] = self._diagnostic_prefix + np.arange(self.n, dtype=np.uint64)
        self._diagnostic_arrays.update({k: np.zeros(self._cap) for k in ('work_total', 'work_dc', 'work_rf')})
        if direct_rf:
            self._diagnostic_arrays['work_rf_direct'] = np.zeros(self._cap)
            self._diagnostic_arrays['rf_valid_since'] = np.full(self._cap, np.nan)

    # views on the active particles --------------------------------------
    @property
    def z(self):
        return self._z[: self.n]

    @property
    def y(self):
        return self._y[: self.n]

    @property
    def u0(self):
        return self._u0[: self.n]

    @property
    def u1(self):
        return self._u1[: self.n]

    @property
    def u2(self):
        return self._u2[: self.n]

    @property
    def w(self):
        return self._w[: self.n]

    def arrays(self):
        return self._z, self._y, self._u0, self._u1, self._u2, self._w

    def gamma(self, relativistic=True):
        if not relativistic:
            return np.ones(self.n)
        uu = self.u0 ** 2 + self.u1 ** 2 + self.u2 ** 2
        return np.sqrt(1.0 + uu / C.c ** 2)

    def snapshot(self, nmax, rng, relativistic=True):
        n = self.n
        if n > nmax:
            idx = np.sort(rng.choice(n, nmax, replace=False))
        else:
            idx = slice(None)
        out = {f: getattr(self, f)[idx].copy() for f in _FIELDS}
        if self._diagnostic_arrays is not None:
            out.update({f: a[:n][idx].copy() for f, a in self._diagnostic_arrays.items()})
        return out
