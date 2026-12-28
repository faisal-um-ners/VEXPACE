"""Secondary electron emission (SEE) from walls and objects.

Electron-induced emission has three channels, as in the bounded-plasma code EDIPIC
(D. Sydorenko, PhD thesis, U. Saskatchewan 2006) and in Vaughan's model:

* elastic reflection (coefficient r_e): the electron returns with its energy,
  specularly or diffusely;
* inelastic backscattering (r_i): the electron returns with an energy drawn
  uniformly between 0 and its incident energy;
* true secondaries (delta): new electrons with a thermal spectrum of temperature T.

``vaughan`` yields (energies in eV, theta from the surface normal)::

    E_max(theta)     = E_max (1 + k_s theta^2 / pi)
    delta_max(theta) = delta_max (1 + k_s theta^2 / (2 pi))
    v                = (E - E_0) / (E_max(theta) - E_0)
    delta_V          = delta_max(theta) (v exp(1 - v))^k,   k = 0.62 (v < 1), 0.25 (v >= 1),
                       0 for E <= E_0                         [Vaughan, IEEE TED 36, 1963 (1989)]
    r_e              = elastic peak (low energy) + f_e,high delta_V
    r_i              = f_i delta_V
    delta            = (1 - f_e,high - f_i) delta_V

``vaughan_1993`` is the revised formula (Vaughan, IEEE TED 40, 830, 1993) as used in coaxial
multipactor studies (e.g. Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508, 2026); true
secondaries only, with E_0 the threshold energy::

    E_max(theta)     = E_max (1 + k_s theta^2 / (2 pi)),  delta_max(theta) as above
    w                = (E - E_0) / (E_max(theta) - E_0)
    delta            = delta_max(theta) (w exp(1 - w))^0.56     for 0 < w < 1
                       delta_max(theta) (w exp(1 - w))^0.25     for 1 <= w < 3.6
                       1.125 delta_max(theta) w^-0.35           for w >= 3.6

The low-energy elastic peak rises linearly from the threshold E_e0, peaks with r_max at
E_e,max and decays over the half-width dE_e.  ``constant`` gives each channel a constant
coefficient between E_min and E_max.

Ion-induced emission: an ion with energy >= E_min releases on average gamma electrons.

Sampling (per incident macro-particle, which keeps its weight): a random number picks
elastic or inelastic return; otherwise true secondaries are emitted with probability delta
(total yield <= 1) or, when the total yield exceeds 1, the remaining fraction emits
delta / (1 - r_e - r_i) electrons on average (integer part plus a random fraction).
The mean yields equal the coefficients exactly in either case.  With ``weighted`` sampling
each incident macro-particle instead returns exactly one macro-particle, of a channel picked
with probability proportional to its coefficient and with its weight multiplied by the total
yield (the weighted-sheet method of multipactor Monte Carlo models; the particle number stays
constant while the physical number grows or decays).

Emission law of returned and secondary electrons:
* ``lambertian``: cosine law per solid angle (sin theta = sqrt(R)); true secondaries
  have the flux-Maxwellian spectrum E exp(-E/T) (a half-Maxwellian emitted at temperature T);
* ``edipic``: the EDIPIC law (any geometry), sin theta = R and spectrum sqrt(E) exp(-E/T);
* ``planar_cosine``: the emission angle from the normal has density cos(theta) in the plane of
  the normal and the out-of-plane direction (in RZ: the azimuthal direction), i.e. sin theta
  uniform in [-1, 1], with the spectrum E exp(-E/T) (Iqbal et al. 2026, eqs. 6-7);
* ``normal``: along the surface normal with the single energy T (the cold-emission model of
  multipactor theory: Hatch & Williams 1954, Vaughan 1988, Kishek et al. 1998).

Comparison with EDIPIC: benchmarks/edipic_compare and docs/SEE.md; all methods: docs/METHODS.md.
"""
from __future__ import annotations

import math

import numpy as np

from .. import constants as C
from .species import Species

EV = C.e

SIDE_NAMES = ("z_min", "z_max", "y_min", "y_max")
# inward normal (n_z, n_y) of each domain side
SIDE_NORMALS = {1: (1.0, 0.0), 2: (-1.0, 0.0), 3: (0.0, 1.0), 4: (0.0, -1.0)}
SEE_MATERIALS = ("conductor", "surface_impedance", "dielectric", "absorber")


def vaughan(E, theta, delta_max, E_max, E_0, ks):
    """Vaughan (1989) total yield as used by EDIPIC; E in eV, theta in rad (arrays)."""
    E = np.asarray(E, float)
    theta = np.asarray(theta, float)
    Em = E_max * (1.0 + ks * theta ** 2 / math.pi)
    dm = delta_max * (1.0 + ks * theta ** 2 / (2.0 * math.pi))
    v = (E - E_0) / np.maximum(Em - E_0, 1e-30)
    k = np.where(v < 1.0, 0.62, 0.25)
    out = dm * np.power(np.maximum(v, 0.0) * np.exp(1.0 - v), k)
    return np.where(E > E_0, out, 0.0)


def vaughan_1993(E, theta, delta_max, E_max, E_0, ks):
    """Revised Vaughan (1993) yield with threshold E_0 and the high-energy tail (arrays)."""
    E = np.asarray(E, float)
    theta = np.asarray(theta, float)
    Em = E_max * (1.0 + ks * theta ** 2 / (2.0 * math.pi))
    dm = delta_max * (1.0 + ks * theta ** 2 / (2.0 * math.pi))
    w = np.maximum((E - E_0) / np.maximum(Em - E_0, 1e-30), 1e-300)
    k = np.where(w < 1.0, 0.56, 0.25)
    mid = dm * np.power(w * np.exp(1.0 - w), k)
    out = np.where(w < 3.6, mid, 1.125 * dm * np.power(w, -0.35))
    return np.where(E > E_0, out, 0.0)


def elastic_peak(E, E_e0, E_em, r_max, dE):
    """Low-energy elastic reflection peak (zero below E_e0, maximum r_max at E_em)."""
    E = np.asarray(E, float)
    rise = r_max * np.exp(-(E - E_em) / max(E_em - E_e0, 1e-30)) * (E - E_e0) / max(E_em - E_e0, 1e-30)
    fall = r_max * np.exp(-(E - E_em) / max(dE, 1e-30)) * (E - E_em + dE) / max(dE, 1e-30)
    return np.where(E >= E_em, fall, np.where(E > E_e0, rise, 0.0))


class SurfaceSEE:
    """Evaluated SEE settings of one surface (a domain side or an object)."""

    def __init__(self, cfg: dict, ev, name: str):
        self.name = name
        num = lambda k, d: float(ev.num(cfg.get(k, d)))  # noqa: E731
        self.electron = str(cfg.get("see_electron", "vaughan"))
        if self.electron not in ("off", "constant", "vaughan", "vaughan_1993"):
            raise ValueError(f"{name}: unknown electron-induced SEE model {self.electron!r}")
        self.species = str(cfg.get("see_species", "") or "").strip()
        self.law = str(cfg.get("see_emission_law", "lambertian"))
        if self.law not in ("lambertian", "edipic", "normal", "planar_cosine"):
            raise ValueError(f"{name}: unknown SEE emission law {self.law!r}")
        self.specular = str(cfg.get("see_elastic_type", "diffuse")) == "specular"
        self.sampling = str(cfg.get("see_sampling", "split"))
        if self.sampling not in ("split", "weighted"):
            raise ValueError(f"{name}: unknown SEE sampling {self.sampling!r}")
        self.T = num("see_true_T", "2")
        # constant model
        self.c_true = num("see_const_true", "0.3")
        self.c_el = num("see_const_elastic", "0")
        self.c_in = num("see_const_inelastic", "0")
        self.c_Emin = num("see_const_E_min", "0")
        self.c_Emax = num("see_const_E_max", "1e4")
        # Vaughan model
        self.dmax = num("see_delta_max", "2.0")
        self.Emax = num("see_E_max", "300")
        self.E0 = num("see_E_0", "12.5")
        self.ks = num("see_smoothness", "1")
        self.el_E0 = num("see_elastic_E_0", "2")
        self.el_Em = num("see_elastic_E_max", "10")
        self.el_r = num("see_elastic_peak", "0.55")
        self.el_dE = num("see_elastic_width", "14")
        self.el_hi = num("see_elastic_fraction", "0.03")
        self.in_f = num("see_inelastic_fraction", "0.07")
        # ion-induced
        self.gamma = num("see_ion_gamma", "0")
        self.ion_Emin = num("see_ion_E_min", "0")
        self.ion_T = num("see_ion_T", "1")
        for key, val in (("true-secondary temperature", self.T), ("ion-induced electron temperature", self.ion_T)):
            if not val > 0:
                raise ValueError(f"{name}: SEE {key} must be positive")
        if self.gamma < 0:
            raise ValueError(f"{name}: ion-induced yield gamma must be >= 0")
        if self.electron in ("vaughan", "vaughan_1993") and not (self.Emax > self.E0 >= 0 and self.dmax >= 0):
            raise ValueError(f"{name}: Vaughan SEE needs E_max > E_0 >= 0 and delta_max >= 0")
        if self.electron == "vaughan" and not (self.el_Em > self.el_E0):
            raise ValueError(f"{name}: elastic peak energy must exceed the elastic threshold")

    # coefficients ---------------------------------------------------------------
    def coefficients(self, E, theta):
        """(r_elastic, r_inelastic, delta_true) for incident energies E (eV) and angles theta."""
        E = np.asarray(E, float)
        z = np.zeros_like(E)
        if self.electron == "off":
            return z, z, z
        if self.electron == "constant":
            on = (E > self.c_Emin) & (E <= self.c_Emax)
            return (np.where(on, self.c_el, 0.0), np.where(on, self.c_in, 0.0), np.where(on, self.c_true, 0.0))
        if self.electron == "vaughan_1993":
            return z, z, vaughan_1993(E, theta, self.dmax, self.Emax, self.E0, self.ks)
        dv = vaughan(E, theta, self.dmax, self.Emax, self.E0, self.ks)
        re = elastic_peak(E, self.el_E0, self.el_Em, self.el_r, self.el_dE) + self.el_hi * dv
        ri = self.in_f * dv
        dt = np.maximum(dv * (1.0 - self.el_hi - self.in_f), 0.0)
        return re, ri, dt


def speed_from_energy(E_J, m, rel):
    """|u| (= gamma v when relativistic) for kinetic energy E_J."""
    if rel:
        g = 1.0 + E_J / (m * C.c ** 2)
        return C.c * np.sqrt(np.maximum(g * g - 1.0, 0.0))
    return np.sqrt(2.0 * np.maximum(E_J, 0.0) / m)


class SecondaryEmission:
    """Generates secondaries for particles that a step removed at SEE surfaces."""

    def __init__(self, sim):
        self.s = sim
        m = sim.model
        g = sim.grid
        self.surfaces = {}            # flag value -> SurfaceSEE
        for k, side in enumerate(SIDE_NAMES):
            if g.dim == 1 and k >= 2:
                break
            b = m["boundaries"][side]
            if b.get("see_enabled", False) and sim.pbc[k] == 0:
                label = (b.get("name") or "").strip() or side
                self.surfaces[k + 1] = SurfaceSEE(b, sim.ev, label)
        for k, o in enumerate(m["objects"]):
            if o.get("see_enabled", False):
                mat = o.get("material", "conductor")
                if mat not in SEE_MATERIALS:
                    raise ValueError(f"Object '{o.get('name')}': secondary emission needs a conductor, "
                                     f"surface-impedance, dielectric or absorber material (not {mat}).")
                self.surfaces[10 + k] = SurfaceSEE(o, sim.ev, o.get("name", f"obj{k}"))
        self.active = bool(self.surfaces)
        if not self.active:
            return
        if sim.work_centered:
            raise ValueError("Secondary electron emission is not available with work-centered EM coupling.")
        self.electrons = [sp for sp in sim.species if sp.q < 0 and sp.m < 10 * C.me]
        if not self.electrons:
            raise ValueError("Secondary electron emission needs an electron species to emit into.")
        self.target = {}
        for f, surf in self.surfaces.items():
            if surf.species:
                if surf.species not in sim.sp_by_name:
                    raise ValueError(f"{surf.name}: secondary species '{surf.species}' does not exist.")
                self.target[f] = sim.sp_by_name[surf.species]
            else:
                self.target[f] = self.electrons[0]
        self.dielectric = any(f >= 10 and m["objects"][f - 10].get("material") == "dielectric"
                              and m["objects"][f - 10].get("collect_charge", True) for f in self.surfaces)
        self.order = sorted(self.surfaces)
        self.names = [self.surfaces[f].name for f in self.order]
        self.slot = {f: i for i, f in enumerate(self.order)}
        self.emitted = np.zeros(len(self.order))      # emitted charge per surface since last history row
        # per surface, sums of macro-particle weights: incident electrons, elastic, inelastic,
        # true secondaries, incident ions, ion-induced electrons
        self.counts = np.zeros((len(self.order), 6))

    # geometry ------------------------------------------------------------------
    def _obj_at(self, z, y):
        s, g = self.s, self.s.grid
        if s.local_es is not None:
            out = np.full(len(z), -1)
            inside = (z >= g.z_min) & (z < g.z_max) & (y >= g.y_min) & (y < g.y_max)
            if inside.any():
                ids = np.asarray(s.local_es.mesh.finder(z[inside], y[inside]), int)
                ok = ids >= 0
                vals = np.full(ids.shape, -1)
                vals[ok] = s.local_es.P.cell_obj[ids[ok]]
                out[inside] = vals
            return out
        if g.dim == 1:
            i = np.floor(g.lz(z)).astype(np.int64)
            ok = (i >= 0) & (i < g.nz)
            out = np.full(len(z), -1)
            out[ok] = s.mats.cell_obj[i[ok]]
            return out
        i = np.floor(g.lz(z)).astype(np.int64)
        j = np.floor(g.ly(y)).astype(np.int64)
        ok = (i >= 0) & (i < g.nz) & (j >= 0) & (j < g.ny)
        out = np.full(len(z), -1)
        out[ok] = s.mats.cell_obj[i[ok], j[ok]]
        return out

    def _object_impact(self, k, zo, yo, zn, yn, uz, uy):
        """Impact point (just outside) and outward normal for particles that entered object k."""
        s, g = self.s, self.s.grid
        n = len(zo)
        start_obj = self._obj_at(zo, yo)
        good = start_obj < 0
        a = np.zeros(n)
        b = np.ones(n)
        dz, dy = zn - zo, yn - yo
        for _ in range(48):
            c = 0.5 * (a + b)
            inside = self._obj_at(zo + c * dz, yo + c * dy) == k
            b = np.where(inside, c, b)
            a = np.where(inside, a, c)
        zi, yi = zo + a * dz, yo + a * dy           # last point outside
        zb, yb = zo + b * dz, yo + b * dy           # first point inside
        nz_ = np.zeros(n)
        ny_ = np.zeros(n)
        if g.dim == 1:
            nz_[:] = np.where(dz > 0, -1.0, 1.0)
        elif s.local_es is not None:
            mesh = s.local_es.mesh
            ids = np.asarray(mesh.finder(zi, yi), int)
            h = np.where(ids >= 0, mesh.altitude[np.maximum(ids, 0)], mesh.hmin)
            r = 0.25 * h
            for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                cz, cy = math.cos(ang), math.sin(ang)
                pz = np.clip(zi + r * cz, g.z_min, np.nextafter(g.z_max, g.z_min))
                py = np.clip(yi + r * cy, g.y_min, np.nextafter(g.y_max, g.y_min))
                hit = self._obj_at(pz, py) == k
                nz_ -= hit * cz
                ny_ -= hit * cy
        else:
            io, jo = np.floor(g.lz(zi)), np.floor(g.ly(yi))
            ib, jb = np.floor(g.lz(zb)), np.floor(g.ly(yb))
            di, dj = io - ib, jo - jb
            pick_z = (di != 0) & ((dj == 0) | (np.abs(dz) / g.dz >= np.abs(dy) / g.dy))
            nz_ = np.where(pick_z, np.sign(di), 0.0)
            ny_ = np.where(pick_z, 0.0, np.sign(dj))
        nrm = np.hypot(nz_, ny_)
        bad = (nrm == 0) | ~good
        if bad.any():                               # fall back: against the incident direction
            vv = np.hypot(uz, uy)
            vv = np.where(vv > 0, vv, 1.0)
            nz_ = np.where(bad, -uz / vv, nz_)
            ny_ = np.where(bad, -uy / vv, ny_)
            nrm = np.hypot(nz_, ny_)
            nrm = np.where(nrm > 0, nrm, 1.0)
            zi = np.where(good, zi, zo)
            yi = np.where(good, yi, yo)
        return zi, yi, nz_ / nrm, ny_ / nrm

    def _side_impact(self, f, zo, yo, zn, yn):
        g = self.s.grid
        eps_z = 1e-9 * (g.z_max - g.z_min)
        eps_y = 1e-9 * (g.y_max - g.y_min) if g.dim == 2 else 0.0
        if f in (1, 2):
            wall = g.z_min if f == 1 else g.z_max
            d = zn - zo
            t = np.clip(np.where(d != 0, (wall - zo) / np.where(d != 0, d, 1.0), 0.0), 0.0, 1.0)
            zi = np.full(len(zo), wall + (eps_z if f == 1 else -eps_z))
            yi = yo + t * (yn - yo) if g.dim == 2 else yo
        else:
            wall = g.y_min if f == 3 else g.y_max
            d = yn - yo
            t = np.clip(np.where(d != 0, (wall - yo) / np.where(d != 0, d, 1.0), 0.0), 0.0, 1.0)
            yi = np.full(len(yo), wall + (eps_y if f == 3 else -eps_y))
            zi = zo + t * (zn - zo)
        if g.dim == 2:
            zi = np.clip(zi, g.z_min, g.z_max - eps_z)
            yi = np.clip(yi, g.y_min, g.y_max - eps_y)
        nz_, ny_ = SIDE_NORMALS[f]
        n = len(zo)
        # exact wall point (for the current deposit of EM births) and a start point just inside
        zw, yw = zi.copy(), yi.copy()
        if f in (1, 2):
            zw[:] = wall
        else:
            yw[:] = wall
        return zi, yi, np.full(n, nz_), np.full(n, ny_), zw, yw

    # sampling ------------------------------------------------------------------
    def _directions(self, law, n, rng):
        """Emission direction cosines (normal, tangent-1, tangent-2) of n particles."""
        if law == "normal":
            return np.ones(n), np.zeros(n), np.zeros(n)
        r = rng.random(n)
        st = np.sqrt(r) if law == "lambertian" else r
        ct = np.sqrt(np.maximum(1.0 - st * st, 0.0))
        if law == "planar_cosine":
            return ct, np.zeros(n), st * np.where(rng.random(n) < 0.5, -1.0, 1.0)
        phi = 2.0 * np.pi * rng.random(n)
        return ct, st * np.cos(phi), st * np.sin(phi)

    def _thermal_energy(self, law, T_eV, n, rng):
        if law == "normal":
            return np.full(n, T_eV)
        shape = 2.0 if law in ("lambertian", "planar_cosine") else 1.5
        return rng.gamma(shape, T_eV, n)

    def _split(self, surf, w, re, ri, dt_, umag, E_J, tgt, slot, parts, rng):
        """Integer-number sampling: each incident macro-particle returns 0, 1 or more particles
        of its own weight."""
        s = self.s
        n = len(w)
        back = re + ri
        R = rng.random(n)
        el = R <= re
        ine = (R > re) & (R <= back)
        tot = back + dt_
        ntrue = np.zeros(n, dtype=np.int64)
        low = tot <= 1.0
        ntrue[low & (R > back) & (R <= tot)] = 1
        hi = ~low & ~el & ~ine
        if hi.any():
            ratio = dt_[hi] / np.maximum(1.0 - back[hi], 1e-300)
            base = np.floor(ratio)
            ntrue[hi] = (base + (rng.random(hi.sum()) < ratio - base)).astype(np.int64)
        wsum = w.sum()
        self.counts[slot, :4] += [wsum, w[el].sum(), w[ine].sum(), (w * ntrue).sum()]
        if el.any():
            i = np.flatnonzero(el)
            parts.append(("elastic", i, umag[i], None))
        if ine.any():
            i = np.flatnonzero(ine)
            Enew = E_J[i] * rng.random(i.size)
            parts.append(("inelastic", i, speed_from_energy(Enew, tgt.m, s.rel), None))
        if ntrue.any():
            i = np.repeat(np.arange(n), ntrue)
            Enew = self._thermal_energy(surf.law, surf.T, i.size, rng) * EV
            parts.append(("true", i, speed_from_energy(Enew, tgt.m, s.rel), None))

    # main entry ----------------------------------------------------------------
    def process(self, sp, flag, zo, yo):
        """Secondaries of the particles of ``sp`` flagged as absorbed (flag) this step.

        zo, yo are positions before the push (None: start of segment unknown).
        Returns a list of (target species, dict(z, y, z_birth, y_birth, u0, u1, u2, w), surface flag)."""
        s = self.s
        g = s.grid
        out = []
        lost = np.flatnonzero(flag[:sp.n] != 0)
        if lost.size == 0:
            return out
        is_e = sp.q < 0 and sp.m < 10 * C.me
        is_ion = sp.q > 0
        if not (is_e or is_ion):
            return out
        fl = flag[lost]
        for f in np.unique(fl):
            surf = self.surfaces.get(int(f))
            if surf is None:
                continue
            idx = lost[fl == f]
            if (is_e and surf.electron == "off") or (is_ion and surf.gamma <= 0):
                self.counts[self.slot[int(f)], 0 if is_e else 4] += sp.w[idx].sum()
                continue
            births = self._surface(surf, int(f), sp, idx, zo, yo, is_e)
            if births is not None:
                out.append((self.target[int(f)], births, int(f)))
        return out

    def _surface(self, surf, f, sp, idx, zo_all, yo_all, is_e):
        s, g, rng = self.s, self.s.grid, self.s.rng
        zn, yn = sp.z[idx].copy(), sp.y[idx].copy()
        u0, u1, u2, w = sp.u0[idx], sp.u1[idx], sp.u2[idx], sp.w[idx]
        if zo_all is not None:
            zo, yo = zo_all[idx], yo_all[idx]
        else:
            zo, yo = zn - u0 * s.dt, yn - u1 * s.dt
        if g.dim == 1:
            yo = yn = np.zeros(len(idx))
        if s.wall_impact is not None:
            # conformal walls: the track was clipped at the true wall, whose normal is known
            nz_, ny_ = s.wall_impact[sp.name][idx].T
            off = 1e-6 * min(g.dz, g.dy)
            zi, yi = zn + off * nz_, yn + off * ny_
            zw, yw = zi, yi
        elif f < 10:
            zi, yi, nz_, ny_, zw, yw = self._side_impact(f, zo, yo, zn, yn)
        else:
            zi, yi, nz_, ny_ = self._object_impact(f - 10, zo, yo, zn, yn, u0, u1 if g.dim == 2 else 0 * u0)
            zw, yw = zi, yi
        uu2 = u0 * u0 + u1 * u1 + u2 * u2
        umag = np.sqrt(uu2)
        if s.rel:
            gam = np.sqrt(1.0 + uu2 / C.c ** 2)
            E_J = (gam - 1.0) * sp.m * C.c ** 2
        else:
            E_J = 0.5 * sp.m * uu2
        E = E_J / EV
        un = u0 * nz_ + u1 * ny_ if g.dim == 2 else u0 * nz_
        cos_in = np.clip(np.abs(un) / np.where(umag > 0, umag, 1.0), 0.0, 1.0)
        theta = np.arccos(cos_in)
        tgt = self.target[f]
        slot = self.slot[f]
        parts = []                          # (index into idx, |u| , kind, specular?)
        if is_e:
            re, ri, dt_ = surf.coefficients(E, theta)
            back = re + ri
            if np.any(back > 1.0 + 1e-12):
                raise ValueError(f"{surf.name}: elastic + inelastic SEE coefficients exceed 1 "
                                 f"(max {back.max():.3f}); reduce them.")
            if surf.sampling == "weighted":
                tot = re + ri + dt_
                R = rng.random(len(idx)) * tot
                on = tot > 0
                el = on & (R < re)
                ine = on & ~el & (R < re + ri)
                tru = on & ~el & ~ine
                wt = w * tot
                self.counts[slot, :4] += [w.sum(), wt[el].sum(), wt[ine].sum(), wt[tru].sum()]
                if el.any():
                    i = np.flatnonzero(el)
                    parts.append(("elastic", i, umag[i], tot[i]))
                if ine.any():
                    i = np.flatnonzero(ine)
                    parts.append(("inelastic", i, speed_from_energy(E_J[i] * rng.random(i.size), tgt.m, s.rel),
                                  tot[i]))
                if tru.any():
                    i = np.flatnonzero(tru)
                    Enew = self._thermal_energy(surf.law, surf.T, i.size, rng) * EV
                    parts.append(("true", i, speed_from_energy(Enew, tgt.m, s.rel), tot[i]))
            else:
                self._split(surf, w, re, ri, dt_, umag, E_J, tgt, slot, parts, rng)
        else:
            ok = E >= surf.ion_Emin
            if surf.sampling == "weighted" and surf.gamma > 0:
                self.counts[slot, 4:] += [w.sum(), (w[ok] * surf.gamma).sum()]
                if ok.any():
                    i = np.flatnonzero(ok)
                    Enew = self._thermal_energy(surf.law, surf.ion_T, i.size, rng) * EV
                    parts.append(("true", i, speed_from_energy(Enew, tgt.m, s.rel), np.full(i.size, surf.gamma)))
                ok = ok & False
            nsec = np.zeros(len(idx), dtype=np.int64)
            if ok.any():
                base = math.floor(surf.gamma)
                frac = surf.gamma - base
                nsec[ok] = base + (rng.random(ok.sum()) < frac)
            if not (surf.sampling == "weighted" and surf.gamma > 0):
                self.counts[slot, 4:] += [w.sum(), (w * nsec).sum()]
            if nsec.any():
                i = np.repeat(np.arange(len(idx)), nsec)
                Enew = self._thermal_energy(surf.law, surf.ion_T, i.size, rng) * EV
                parts.append(("true", i, speed_from_energy(Enew, tgt.m, s.rel), None))
        if not parts:
            return None
        Z, Y, ZW, YW, U0, U1, U2, W = [], [], [], [], [], [], [], []
        for kind, i, sp_u, mult in parts:
            nzi, nyi = nz_[i], ny_[i]
            if kind == "elastic" and surf.specular:
                if g.dim == 2:
                    un_i = u0[i] * nzi + u1[i] * nyi
                    a0 = u0[i] - 2 * un_i * nzi
                    a1 = u1[i] - 2 * un_i * nyi
                else:
                    a0 = -u0[i]
                    a1 = u1[i].copy()
                a2 = u2[i].copy()
            else:
                cn, c1, c2 = self._directions(surf.law, i.size, rng)
                if g.dim == 2:
                    # in-plane tangent t = (-n_y, n_z); out-of-plane third component
                    a0 = sp_u * (cn * nzi - c1 * nyi)
                    a1 = sp_u * (cn * nyi + c1 * nzi)
                    a2 = sp_u * c2
                else:
                    a0 = sp_u * cn * nzi
                    a1 = sp_u * c1
                    a2 = sp_u * c2
            Z.append(zi[i])
            Y.append(yi[i])
            ZW.append(zw[i])
            YW.append(yw[i])
            U0.append(a0)
            U1.append(a1)
            U2.append(a2)
            W.append(w[i] if mult is None else w[i] * mult)
        zb, yb = np.concatenate(Z), np.concatenate(Y)
        zw, yw = np.concatenate(ZW), np.concatenate(YW)
        u0n, u1n, u2n, wn = (np.concatenate(a) for a in (U0, U1, U2, W))
        if tgt.z_only:
            u1n[:] = 0.0
            u2n[:] = 0.0
        elif tgt.y_only:
            u0n[:] = 0.0
            u2n[:] = 0.0
        # Random birth time: each secondary flies for a time tau = frac inside the step in the local field.
        # Its position is then at the end of the step and, as for every leapfrog particle, its velocity
        # half a step earlier: u = u_birth + a (tau - dt/2).
        frac = rng.random(len(wn)) * s.dt
        a0, a1, a2 = self._acceleration(tgt, zb, yb, u0n, u1n, u2n, wn)
        m0, m1, m2 = u0n + 0.5 * a0 * frac, u1n + 0.5 * a1 * frac, u2n + 0.5 * a2 * frac
        gam = np.sqrt(1.0 + (m0 ** 2 + m1 ** 2 + m2 ** 2) / C.c ** 2) if s.rel else 1.0
        # in RZ the drift in the meridional (z, r) plane is adequate for the sub-step
        zz = zb + m0 / gam * frac
        yy = yb + m1 / gam * frac if g.dim == 2 else yb
        lag = frac - 0.5 * s.dt
        u0n, u1n, u2n = u0n + a0 * lag, u1n + a1 * lag, u2n + a2 * lag
        self.emitted[slot] += tgt.q * wn.sum()
        return {"z": zz, "y": yy, "z_birth": zw, "y_birth": yw, "z_start": zb, "y_start": yb,
                "u0": u0n, "u1": u1n, "u2": u2n, "w": wn}

    def _acceleration(self, tgt, z, y, u0, u1, u2, w):
        """du/dt of the new electrons at their birth points, with the fields the pusher gathers there."""
        s = self.s
        born = Species(tgt.spec, s.ev, tgt.index, capacity=len(z))
        born.add(z, y, u0, u1, u2, w)
        E0, E1, E2, B0, B1, B2 = s._gather(born)
        gam = np.sqrt(1.0 + (u0 ** 2 + u1 ** 2 + u2 ** 2) / C.c ** 2) if s.rel else 1.0
        v0, v1, v2 = (s.hand * u / gam for u in (u0, u1, u2))
        a0 = tgt.qm * (E0 + v1 * B2 - v2 * B1)
        a1 = tgt.qm * (E1 + v2 * B0 - v0 * B2)
        a2 = tgt.qm * (E2 + v0 * B1 - v1 * B0)
        if tgt.z_only:
            a1, a2 = 0.0 * a1, 0.0 * a2
        elif tgt.y_only:
            a0, a2 = 0.0 * a0, 0.0 * a2
        return a0, a1, a2

    def history_columns(self):
        return [f"Isee_{n}".replace(" ", "_") for n in self.names]

    def history_values(self, dtint):
        e = self.s.comm.allreduce(self.emitted.copy()) if self.s.size > 1 else self.emitted
        vals = list(e / dtint)
        self.emitted[:] = 0.0
        return vals
