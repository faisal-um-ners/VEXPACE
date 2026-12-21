"""Independent implementation of the multi-sheet Monte Carlo model of Iqbal, Mashrafi & Zhang,
Phys. Plasmas 33, 123508 (2026), Sec. II, without space charge (their sheets carry N0 = 1 electron
over L = 1 m, so the space-charge and image forces are negligible at onset).

Each sheet moves radially in the quasi-static coaxial field (their Eq. 3)

    E_r(r, t) = V0 sin(w t) / (r (D_v + D_d / eps_r)),   D_v = ln(R_v,out / R_v,in), D_d = ln(c / b),

with V0 sin(w t) the potential of the inner conductor.  At an impact the sheet weight is multiplied by
the revised Vaughan yield (Eqs. 16-18) and a new sheet leaves the same wall with an energy drawn from
E/E0m^2 exp(-E/E0m) and an angle from the tangent with density sin(alpha)/2 (Eqs. 6-7); its tangential
velocity is azimuthal.  ``centrifugal=False`` is the paper's equation of motion (d v_phi / dt = 0, no
centrifugal term); ``centrifugal=True`` conserves the angular momentum r v_phi and adds v_phi^2 / r, as
a particle-in-cell code in RZ does.  Growth per RF period: delta_ens = (N(10 T) / N(T))^(1/9) (Eq. 20).

Seeding is a parameter: ``seed_energy_eV`` > 0 launches the M seed sheets from the inner wall along the
normal with that energy, at RF phases 2 pi k / M during the first period (the same as the VEXPACE
emitter used in bench_iqbal2026.py); ``seed_energy_eV = None`` samples them from the emission law.
"""
from __future__ import annotations

import math

import numpy as np

QE, ME = 1.602176634e-19, 9.1093837015e-31


def vaughan_1993(E, xi, dmax0, Emax0, Eth, ks=1.0):
    Em = Emax0 * (1 + ks * xi ** 2 / (2 * math.pi))
    dm = dmax0 * (1 + ks * xi ** 2 / (2 * math.pi))
    w = (E - Eth) / (Em - Eth)
    out = np.zeros_like(E)
    a = (w > 0) & (w < 1)
    b = (w >= 1) & (w < 3.6)
    c = w >= 3.6
    out[a] = dm[a] * (w[a] * np.exp(1 - w[a])) ** 0.56
    out[b] = dm[b] * (w[b] * np.exp(1 - w[b])) ** 0.25
    out[c] = 1.125 * dm[c] * w[c] ** -0.35
    return out


def growth(Vrms, fd_GHz_mm, eps_r=None, M=361, periods=10, steps_per=2000, seed=1, centrifugal=True,
           seed_energy_eV=4.0, a=2e-3, b=3e-3, c=4.5e-3, dmax0=2.5, Emax0=250.0, Eth=19.34, E0m=2.0):
    """Returns (delta_ens, N at whole periods)."""
    rng = np.random.default_rng(seed)
    d = b - a
    f = fd_GHz_mm * 1e9 * 1e-3 / d
    w = 2 * math.pi * f
    T = 1 / f
    Dv = math.log(b / a)
    Dd = math.log(c / b) if eps_r else 0.0
    K = -QE / ME * math.sqrt(2) * Vrms / (Dv + (Dd / eps_r if eps_r else 0.0))   # a_r = K sin(wt) / r
    dt = T / steps_per

    def acc(r, vr, L, t):
        out = K * np.sin(w * t) / r
        if centrifugal:
            out = out + (L / r) ** 2 / r
        return out

    def emit(n, inner):
        E = rng.gamma(2.0, E0m, n) * QE
        v = np.sqrt(2 * E / ME)
        al = np.arccos(1 - 2 * rng.random(n))          # density sin(alpha)/2 on [0, pi]
        vr = v * np.sin(al) * np.where(inner, 1.0, -1.0)
        vphi = v * np.cos(al)
        return vr, vphi

    # seed sheets
    tk = np.arange(M) * T / M
    r = np.full(M, a)
    if seed_energy_eV:
        vr = np.full(M, math.sqrt(2 * seed_energy_eV * QE / ME))
        vphi = np.zeros(M)
    else:
        vr, vphi = emit(M, np.ones(M, bool))
    L = r * vphi if centrifugal else vphi
    N = np.ones(M)
    born = np.zeros(M, bool)
    Nt = {}
    t = 0.0
    nsteps = periods * steps_per
    for k in range(nsteps):
        t1 = t + dt
        # sheets whose launch time falls in this step start with a partial step
        new = (~born) & (tk < t1)
        tau = np.where(born, 0.0, np.clip(tk - t, 0.0, dt))
        born |= new
        act = born & (N > 0)
        h = dt - tau
        ts = t + tau
        i = np.flatnonzero(act)
        r0, v0, L0, h0, t0 = r[i], vr[i], L[i], h[i], ts[i]
        # RK4 with per-sheet step h0
        def deriv(rr, vv, tt):
            return vv, acc(rr, vv, L0, tt)
        k1r, k1v = deriv(r0, v0, t0)
        k2r, k2v = deriv(r0 + 0.5 * h0 * k1r, v0 + 0.5 * h0 * k1v, t0 + 0.5 * h0)
        k3r, k3v = deriv(r0 + 0.5 * h0 * k2r, v0 + 0.5 * h0 * k2v, t0 + 0.5 * h0)
        k4r, k4v = deriv(r0 + h0 * k3r, v0 + h0 * k3v, t0 + h0)
        r1 = r0 + h0 / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v1 = v0 + h0 / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        hit_in = r1 <= a
        hit_out = r1 >= b
        hit = hit_in | hit_out
        if hit.any():
            j = np.flatnonzero(hit)
            wall = np.where(hit_in[j], a, b)
            dr = r1[j] - r0[j]
            s = np.clip((wall - r0[j]) / np.where(dr != 0, dr, 1.0), 0.0, 1.0)   # impact fraction of the step
            vri = v0[j] + s * (v1[j] - v0[j])
            vpi = L0[j] / wall if centrifugal else L0[j]     # L holds v_phi itself without centrifugal
            E = 0.5 * ME * (vri ** 2 + vpi ** 2) / QE
            xi = np.arctan(np.abs(vpi) / np.maximum(np.abs(vri), 1e-30))
            dl = vaughan_1993(E, xi, np.full(len(j), dmax0), Emax0, Eth)
            ii = i[j]
            N[ii] *= dl
            nvr, nvp = emit(len(j), hit_in[j])
            # new sheet: from the wall, for the rest of the step (one Euler-Cromer sub-step; the step
            # is a small fraction of the transit)
            rem = (1 - s) * h0[j]
            ta = ts[ii] + s * h0[j]
            nL = wall * nvp
            nv = nvr + acc(wall, nvr, nL, ta) * rem
            r1[j] = wall + nv * rem
            v1[j] = nv
            L[ii] = nL if centrifugal else nvp
        r[i], vr[i] = r1, v1
        t = t1
        if (k + 1) % steps_per == 0:
            Nt[(k + 1) // steps_per] = N[born].sum()
    delta = (Nt[periods] / Nt[1]) ** (1.0 / (periods - 1)) if Nt[1] > 0 else 0.0
    return delta, Nt
