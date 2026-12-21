"""Numba kernels of the Monte Carlo collision step.

The kernels never draw random numbers themselves: every random number comes from the MCC
module's own ``numpy.random.Generator`` and is passed in, so runs are reproducible and the random
streams of the rest of VEXPACE are untouched.

Momenta are stored as u = gamma v (or u = v for the classical pusher, ic2 = 0).  With
ic2 = 1/c^2 the kinetic energy is K = m u^2 / (gamma + 1) and the speed v = u / gamma, which reduce
to the classical expressions when ic2 = 0.
"""
import math

import numpy as np
import numba as nb

QE = 1.602176634e-19


@nb.njit(cache=True, inline="always")
def _lookup(tab, x0, dx, eps):
    if eps <= 0.0:
        return tab[0]
    x = (math.log(eps) - x0) / dx
    if x <= 0.0:
        return tab[0]
    i = int(x)
    if i >= tab.shape[0] - 1:
        return tab[tab.shape[0] - 1]
    f = x - i
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@nb.njit(cache=True, inline="always")
def _u_from_K(K, m, ic2):
    """|u| for kinetic energy K (J)."""
    if K <= 0.0:
        return 0.0
    return math.sqrt(K / m * (2.0 + K * ic2 / m))


@nb.njit(cache=True, inline="always")
def _dir(c, ph):
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return s * math.cos(ph), s * math.sin(ph), c


_MAX_CHUNKS = 64


@nb.njit(cache=True, parallel=True)
def max_u2(u0, u1, u2, n):
    """Largest u^2 of the first n particles (in chunks; a maximum does not depend on the order)."""
    part = np.zeros(_MAX_CHUNKS)
    step = (n + _MAX_CHUNKS - 1) // _MAX_CHUNKS
    for t in nb.prange(_MAX_CHUNKS):
        m = 0.0
        for i in range(t * step, min(n, (t + 1) * step)):
            m = max(m, u0[i] * u0[i] + u1[i] * u1[i] + u2[i] * u2[i])
        part[t] = m
    return part.max()


@nb.njit(cache=True)
def electron_accept(idx, r, u0, u1, u2, m, ic2, ngas, dt, x0, dx, s_tot, pmax, acc):
    """Thinning of the null-collision candidates idx: a candidate collides with probability
    P(eps) / P_max, so that every electron collides with exactly P = 1 - exp(-n sigma_T v dt).
    Returns the number of accepted candidates (their indices first in acc)."""
    k = 0
    for j in range(idx.shape[0]):
        i = idx[j]
        uu = u0[i] * u0[i] + u1[i] * u1[i] + u2[i] * u2[i]
        g = math.sqrt(1.0 + uu * ic2)
        K = m * uu / (g + 1.0)
        v = math.sqrt(uu) / g
        P = 1.0 - math.exp(-ngas * _lookup(s_tot, x0, dx, K / QE) * v * dt)
        if r[j] * pmax < P:
            acc[k] = i
            k += 1
    return k


@nb.njit(cache=True)
def electron_collide(idx, rnd, u0, u1, u2, w, m, ic2, M_gas, x0, dx,
                     s_ela, s_exc, exc_loss, s_iz, E_iz, on_ela, on_exc, on_iz,
                     new_idx, new_u, cnt, wcnt, eloss):
    """Scatter the electrons idx (they already passed the collision test).

    rnd[k, :] holds five uniform numbers per collider: channel, cos theta, phi, and cos theta, phi
    of the ionization-born electron.  cnt = [elastic, excitation, ionization] macro events;
    eloss = weighted energy (J / real particle * weight) lost to [elastic recoil, excitation, ionization].
    wcnt: the same events weighted by the macro-particle weight (real events).
    Returns the number of ionization events (secondary electron velocities in new_u, parent in new_idx).
    """
    nnew = 0
    nex = exc_loss.shape[0]
    mr = m / (m + M_gas)
    for k in range(idx.shape[0]):
        i = idx[k]
        uu = u0[i] * u0[i] + u1[i] * u1[i] + u2[i] * u2[i]
        if uu <= 0.0:
            continue
        g = math.sqrt(1.0 + uu * ic2)
        K = m * uu / (g + 1.0)
        eps = K / QE
        sa = _lookup(s_ela, x0, dx, eps) if on_ela else 0.0
        sx = 0.0
        if on_exc:
            for c in range(nex):
                sx += _lookup(s_exc[c], x0, dx, eps)
        si = _lookup(s_iz, x0, dx, eps) if (on_iz and eps > E_iz) else 0.0
        st = sa + sx + si
        if st <= 0.0:
            continue
        r = rnd[k, 0] * st
        ex, ey, ez = _dir(2.0 * rnd[k, 1] - 1.0, 2.0 * math.pi * rnd[k, 2])
        if r < sa:
            # elastic, isotropic in the centre-of-mass frame of an atom at rest (with recoil)
            cnt[0] += 1
            wcnt[0] += w[i]
            umag = math.sqrt(uu)
            vx = mr * u0[i] + (1.0 - mr) * umag * ex
            vy = mr * u1[i] + (1.0 - mr) * umag * ey
            vz = mr * u2[i] + (1.0 - mr) * umag * ez
            # the formula holds for velocities; keep the direction and scale the energy
            Kn = K * (vx * vx + vy * vy + vz * vz) / uu
            un = _u_from_K(Kn, m, ic2)
            nv = math.sqrt(vx * vx + vy * vy + vz * vz)
            if nv > 0.0:
                u0[i] = un * vx / nv
                u1[i] = un * vy / nv
                u2[i] = un * vz / nv
            eloss[0] += w[i] * (K - Kn)
        elif r < sa + sx:
            cnt[1] += 1
            wcnt[1] += w[i]
            rx = r - sa
            loss = exc_loss[nex - 1]
            acc = 0.0
            for c in range(nex):
                acc += _lookup(s_exc[c], x0, dx, eps)
                if rx < acc:
                    loss = exc_loss[c]
                    break
            Kn = max(eps - loss, 0.0) * QE
            un = _u_from_K(Kn, m, ic2)
            u0[i] = un * ex
            u1[i] = un * ey
            u2[i] = un * ez
            eloss[1] += w[i] * (K - Kn)
        else:
            # ionization: the remaining energy is shared equally, both electrons isotropic
            cnt[2] += 1
            wcnt[2] += w[i]
            Kn = 0.5 * (eps - E_iz) * QE
            un = _u_from_K(Kn, m, ic2)
            u0[i] = un * ex
            u1[i] = un * ey
            u2[i] = un * ez
            sx2, sy2, sz2 = _dir(2.0 * rnd[k, 3] - 1.0, 2.0 * math.pi * rnd[k, 4])
            new_idx[nnew] = i
            new_u[nnew, 0] = un * sx2
            new_u[nnew, 1] = un * sy2
            new_u[nnew, 2] = un * sz2
            nnew += 1
            eloss[2] += w[i] * E_iz * QE
    return nnew


@nb.njit(cache=True)
def ion_collide(idx, u0, u1, u2, w, m, ic2, M_gas, ngas, dt, vth, x0, dx, s_iso, s_bs,
                on_iso, on_bs, pmax, gauss, rnd, cnt, wcnt):
    """Ion-neutral collisions of the null-collision candidates idx, each against one neutral drawn
    from the gas Maxwellian.

    gauss[k, :] = three standard normals (neutral velocity / vth); rnd[k, :] = acceptance, channel,
    cos theta, phi.  A candidate collides with probability (1 - exp(-n sigma_T(g) g dt)) / P_max.
    Isotropic scattering and backscattering in the centre-of-mass frame; for a parent-gas ion
    backscattering is resonant charge exchange (the ion takes the neutral's velocity).
    cnt = [isotropic, backscatter, candidates whose P exceeded P_max (should stay 0)].
    """
    mu = m * M_gas / (m + M_gas)
    fi = m / (m + M_gas)
    fn = M_gas / (m + M_gas)
    for k in range(idx.shape[0]):
        i = idx[k]
        uu = u0[i] * u0[i] + u1[i] * u1[i] + u2[i] * u2[i]
        gm = math.sqrt(1.0 + uu * ic2)
        vx, vy, vz = u0[i] / gm, u1[i] / gm, u2[i] / gm
        nx, ny, nz = vth * gauss[k, 0], vth * gauss[k, 1], vth * gauss[k, 2]
        gx, gy, gz = vx - nx, vy - ny, vz - nz
        gg = math.sqrt(gx * gx + gy * gy + gz * gz)
        ecm = 0.5 * mu * gg * gg / QE
        s1 = _lookup(s_iso, x0, dx, ecm) if on_iso else 0.0
        s2 = _lookup(s_bs, x0, dx, ecm) if on_bs else 0.0
        st = s1 + s2
        if st <= 0.0:
            continue
        P = 1.0 - math.exp(-ngas * st * gg * dt)
        if P > pmax:
            cnt[2] += 1
        if rnd[k, 0] * pmax >= P:
            continue
        cx, cy, cz = fi * vx + fn * nx, fi * vy + fn * ny, fi * vz + fn * nz   # centre of mass
        if rnd[k, 1] * st < s1:
            cnt[0] += 1
            wcnt[0] += w[i]
            ex, ey, ez = _dir(2.0 * rnd[k, 2] - 1.0, 2.0 * math.pi * rnd[k, 3])
            vx, vy, vz = cx + fn * gg * ex, cy + fn * gg * ey, cz + fn * gg * ez
        else:
            cnt[1] += 1
            wcnt[1] += w[i]
            vx, vy, vz = cx - fn * gx, cy - fn * gy, cz - fn * gz
        v2 = vx * vx + vy * vy + vz * vz
        gn = 1.0 / math.sqrt(max(1.0 - v2 * ic2, 1e-300)) if ic2 > 0.0 else 1.0
        u0[i] = gn * vx
        u1[i] = gn * vy
        u2[i] = gn * vz
