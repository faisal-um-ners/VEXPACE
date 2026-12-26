"""Secondary electron emission (SEE) benchmarks.

35  Electron-induced yields measured in PIC runs (beams of macro-electrons on a wall) against the
    yield functions of the EDIPIC code (tabulated by EDIPIC itself) at 0, 45 and 70 degrees, and the
    emitted spectra against their exact moments.
36  Ion-induced emission: emitted current = gamma x ion current above the energy threshold, none
    below it, and the electrode current I_ion (1 + gamma).
37  Two-surface multipactor between parallel plates: growth rate of the electron number against
    the Hatch-Williams / Vaughan single-particle resonance theory with the Vaughan yield.
38  Plasma sheath with secondary emission: VEXPACE against EDIPIC on the same collisionless slab
    (wall potential, wall fluxes, emitted fraction) and the Hobbs-Wesson sheath theory.
40  Two-surface multipactor: electron number per RF period, VEXPACE against EDIPIC.

    python benchmarks/run_all.py see_yields see_ion see_multipactor see_sheath see_multipactor_edipic
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os

import numpy as np

from common import RESULTS, C, Simulation, new_model, plt, record, row  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "edipic_compare", "reference")
QUIET = dict(history_every="1000000", field_every="100000000", particle_every="100000000",
             live_every="100000000")


def _sim(m):
    m["diagnostics"].update(QUIET)
    return Simulation(m, write_output=False, out_dir=os.devnull, log=lambda x: None)


# ---------------------------------------------------------------------------------------------
# 35. yields and spectra
# ---------------------------------------------------------------------------------------------
def _beam_model(E_eV, theta_deg, see, n=20000, geometry="1D-Z", seed=1):
    """Cold macro-electrons next to the z_max wall, moving into it at angle theta."""
    L = 1e-2
    m = new_model(geometry, "electrostatic")
    m["domain"].update(z_min="0", z_max=str(L), nz="20")
    if geometry != "1D-Z":
        m["domain"].update(y_min="0", y_max=str(L), ny="4")
        for side in ("y_min", "y_max"):
            m["boundaries"][side]["field"] = "periodic"
    m["boundaries"]["z_max"].update(dict(see_enabled=True, **see))
    m["species"] = [{"name": "e", "preset": "electron"}]
    v = math.sqrt(2 * E_eV * C.e / C.me)
    th = math.radians(theta_deg)
    dz = L / 20
    cells = 1 if geometry == "1D-Z" else 4
    m["loaders"] = [{"name": "b", "species": "e", "z0": str(L - dz), "z1": str(L), "y0": "0", "y1": str(L),
                     "density": "1", "ppc": str(n // cells), "temperature": "0",
                     "drift": [repr(v * math.cos(th)), repr(v * math.sin(th)), "0"]}]
    m["simulation"].update(dt=repr(dz / (v * math.cos(th)) / 2.0), n_steps="3", relativistic=False,
                           seed=seed)
    return m


def _yield_run(E_eV, theta_deg, see, **kw):
    sim = _sim(_beam_model(E_eV, theta_deg, see, **kw))
    sim.step()
    sim.step()
    sim.step()
    c = sim.see.counts[0]
    return c[1] / c[0], c[2] / c[0], c[3] / c[0], c[0]


def _emitted(sim):
    """Velocities of electrons moving away from the z_max wall (the emitted ones)."""
    sp = sim.species[0]
    sel = sp.u0 < 0
    return sp.u0[sel], sp.u1[sel], sp.u2[sel]


def yields(n=1000000):
    """VEXPACE's yield functions against EDIPIC's own (formula level, 1-2000 eV), then the PIC
    sampling of the three channels with beams of n macro-electrons (relative error, every channel
    of at least 0.02 per incident electron)."""
    tab = np.loadtxt(os.path.join(REF, "edipic_see_coefficients.csv"), delimiter=",")
    energies = (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 600.0, 1000.0, 2000.0)
    see = dict(see_electron="vaughan", see_emission_law="lambertian")
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for k, ang in enumerate((0.0, 45.0, 70.0)):
        t = tab[tab[:, 0] == ang]
        sim0 = _sim(_beam_model(100.0, ang, see, n=10))
        surf = next(iter(sim0.see.surfaces.values()))
        cf = np.array(surf.coefficients(t[:, 1], np.full(len(t), math.radians(ang)))).T
        on = t[:, 2:5] > 1e-6
        ferr = np.abs(cf[on] / t[:, 2:5][on] - 1).max()
        rows.append(row(f"{ang:.0f} deg: yield functions, max relative difference from EDIPIC (1-2000 eV, "
                        f"3 channels)", ferr, 0, 1e-4, absolute=True))
        meas = np.array([_yield_run(E, ang, see, n=n, seed=11 + j)[:3] for j, E in enumerate(energies)])
        ref = np.array([[np.interp(E, t[:, 1], t[:, c]) for c in (2, 3, 4)] for E in energies])
        ax = axs[k]
        for c, (lab, col) in enumerate((("elastic", "C0"), ("inelastic", "C1"), ("true", "C2"))):
            ax.plot(t[:, 1], t[:, 2 + c], color=col, lw=1.2, label=f"EDIPIC {lab}")
            ax.plot(energies, meas[:, c], "o", color=col, ms=5, mfc="none", label=f"VEXPACE {lab}")
        ax.plot(t[:, 1], t[:, 5], "k-", lw=1.4, label="EDIPIC total")
        ax.plot(energies, meas.sum(1), "ks", ms=5, mfc="none", label="VEXPACE total")
        ax.set_xscale("log")
        ax.set_xlim(3, 2000)
        ax.set_xlabel("incident energy (eV)")
        ax.set_title(f"incidence {ang:.0f}° from the normal")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.set_ylabel("yield per incident electron")
            ax.legend(fontsize=7, ncol=2)
        big = ref >= 0.02
        rel = np.abs(meas[big] / ref[big] - 1)
        j = int(np.argmax(rel))
        rows.append(row(f"{ang:.0f} deg: PIC channel yields, max relative error ({big.sum()} channel values "
                        f">= 0.02)", rel[j], 0, 0.02, absolute=True))
        tot = np.abs(meas.sum(1) / ref.sum(1) - 1)[ref.sum(1) >= 0.02].max()
        rows.append(row(f"{ang:.0f} deg: PIC total yield, max relative error", tot, 0, 0.02, absolute=True))
        i300 = energies.index(300.0)
        rows.append(row(f"{ang:.0f} deg: total yield at 300 eV", meas[i300].sum(), ref[i300].sum(), 0.02))
    # emitted spectra of true secondaries: exact moments of each emission law
    T = 3.0
    for law, Emean, cmean in (("lambertian", 2 * T, 2.0 / 3.0), ("edipic", 1.5 * T, math.pi / 4)):
        sim = _sim(_beam_model(100.0, 0.0, dict(see_electron="constant", see_const_true="1",
                                                see_true_T=str(T), see_emission_law=law), n=n))
        for _ in range(3):      # every beam electron has struck the wall; secondaries move away (-z)
            sim.step()
        u0, u1, u2 = _emitted(sim)
        E = 0.5 * C.me * (u0 ** 2 + u1 ** 2 + u2 ** 2) / C.e
        cos = -u0 / np.sqrt(u0 ** 2 + u1 ** 2 + u2 ** 2)
        rows.append(row(f"{law} law: mean energy of true secondaries / T", E.mean() / T, Emean / T, 0.02))
        rows.append(row(f"{law} law: mean cos(emission angle)", cos.mean(), cmean, 0.02))
    fig.suptitle(f"Electron-induced SEE: VEXPACE PIC beams ({n:,} macro-electrons each) vs EDIPIC yield functions")
    fig.tight_layout()
    notes = ("First, VEXPACE's yield functions are compared with EDIPIC's own (Coeff_SEE_Elastic/Inelastic/"
             "True, Vaughan 1989 with EDIPIC's elastic peak), tabulated by EDIPIC 1D every 1 eV from 1 to 2000 eV "
             "with the same parameters (delta_max = 2, E_max = 300 eV, E_0 = 12.5 eV, k_s = 1, elastic "
             "2/10/0.55/14 eV/0.03, inelastic 0.07): they agree to rounding. Then each marker is a VEXPACE PIC "
             f"run in which {n:,} cold macro-electrons of the given energy strike a grounded wall and the SEE "
             "module counts the emitted electrons of each channel; the relative error is checked for every "
             "channel value of at least 0.02 per incident electron (one-sigma sampling error 0.05-0.5 %). The "
             "last rows check the energy and angle moments of the emitted spectra: Lambertian / flux-Maxwellian "
             "<E> = 2T, <cos> = 2/3; EDIPIC law <E> = 1.5T, <cos> = pi/4.")
    return record("35_see_yields_edipic", "SEE yields and spectra vs EDIPIC (Vaughan model, 3 channels)",
                  rows, fig, notes)


# ---------------------------------------------------------------------------------------------
# 36. ion-induced emission
# ---------------------------------------------------------------------------------------------
def ion_model(E_ion, gamma=0.35, Emin=100.0):
    """A cold H+ beam of energy E_ion striking a grounded wall with ion-induced yield gamma."""
    L = 1e-2
    m = new_model("1D-Z", "electrostatic")
    m["domain"].update(z_min="0", z_max=str(L), nz="50")
    m["boundaries"]["z_max"].update(see_enabled=True, see_electron="off", see_ion_gamma=str(gamma),
                                    see_ion_E_min=str(Emin), see_ion_T="2")
    m["species"] = [{"name": "e", "preset": "electron"}, {"name": "i", "preset": "H+"}]
    mi = C.SPECIES_PRESETS["H+"][1]
    v = math.sqrt(2 * E_ion * C.e / mi)
    m["loaders"] = [{"name": "b", "species": "i", "z0": str(0.5 * L), "z1": str(L), "density": "1e3",
                     "ppc": "800", "temperature": "0", "drift": [repr(v), "0", "0"]}]
    dt = L / 50 / v / 2
    nsteps = 120
    m["simulation"].update(dt=repr(dt), n_steps=str(nsteps), relativistic=False)
    return m, nsteps


def ion_gamma():
    rows = []
    gamma, Emin = 0.35, 100.0
    out = {}
    for E_ion in (500.0, 50.0):
        m, nsteps = ion_model(E_ion, gamma, Emin)
        m["diagnostics"].update(QUIET)
        m["diagnostics"]["history_every"] = str(nsteps)
        sim = Simulation(m, write_output=False, out_dir=os.devnull, log=lambda x: None)
        for _ in range(nsteps):
            sim.step()
        H = sim.history_row()
        cols = sim.history_columns()
        c = sim.see.counts[0]
        out[E_ion] = dict(ratio=c[5] / c[4], I_wall=H[cols.index("I_z_max")], I_see=H[cols.index("Isee_z_max")],
                          Q_ion=c[4] * C.e, t=sim.t)
    o = out[500.0]
    rows.append(row("500 eV ions: emitted electrons per ion", o["ratio"], gamma, 0.03))
    I_ion = o["Q_ion"] / o["t"]
    rows.append(row("500 eV ions: wall current / (I_ion (1 + gamma))", o["I_wall"] / (I_ion * (1 + gamma)), 1, 0.03))
    rows.append(row("500 eV ions: SEE current / (gamma I_ion)", -o["I_see"] / (gamma * I_ion), 1, 0.03))
    rows.append(row("50 eV ions (below 100 eV threshold): emitted per ion", out[50.0]["ratio"], 0, 1e-12,
                    absolute=True))
    notes = ("A beam of 800 macro-ions (H+) strikes a grounded wall whose ion-induced yield is gamma = 0.35 above "
             "100 eV. The electrode current must be the ion current plus the current of the electrons that "
             "leave the wall, I_ion (1 + gamma); below the threshold no electron is emitted.")
    return record("36_see_ion_induced", "Ion-induced secondary emission (constant gamma, energy threshold)",
                  rows, None, notes)


# ---------------------------------------------------------------------------------------------
# 37. two-surface multipactor
# ---------------------------------------------------------------------------------------------
MP = dict(f=1e9, d=1.5e-3, E_emit=2.0, dmax=2.0, Emax=300.0, E0=12.5, ks=1.0)


def mp_theory(V0, p=MP):
    """First-order two-surface multipactor (Hatch & Williams; Vaughan 1988), cold normal emission.

    An electron leaves a plate at RF phase phi with speed v0; the field V0 sin(wt)/d accelerates it
    across the gap.  Resonance (transit = half period) requires
        d = v0 pi / w + (e V0 / m d w^2) (2 sin phi + pi cos phi),
    the impact speed is v0 + 2 (e V0 / m d w) cos phi.  The phase is stable (phase focusing) when the
    half-period map phi -> phi' - pi has |d phi'/d phi| < 1.  Returns (phi, E_impact, stable) of the
    resonant phase with 0 < phi < pi/2 + ... or None."""
    w = 2 * math.pi * p["f"]
    d = p["d"]
    v0 = math.sqrt(2 * p["E_emit"] * C.e / C.me)
    a = C.e * V0 / (C.me * d * w * w)        # m

    def s(phi, tau):                         # distance from the emitting plate after time tau
        return v0 * tau + a * (-math.sin(phi + w * tau) + math.sin(phi) + w * tau * math.cos(phi))

    def arrival(phi):
        """Phase at which the electron reaches the far plate (None if it returns or never arrives)."""
        tau, h = 0.0, 1.0 / (p["f"] * 2000)
        prev = 0.0
        for _ in range(20000):
            tau += h
            x = s(phi, tau)
            if x <= 0:
                return None
            if x >= d:
                lo, hi = tau - h, tau
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if s(phi, mid) >= d:
                        hi = mid
                    else:
                        lo = mid
                return phi + w * hi
            prev = x
        return None

    rhs = (d - v0 * math.pi / w) / a
    sols = []
    grid = np.linspace(-math.pi, math.pi, 4001)
    f = 2 * np.sin(grid) + math.pi * np.cos(grid) - rhs
    for i in range(len(grid) - 1):
        if f[i] * f[i + 1] < 0:
            lo, hi = grid[i], grid[i + 1]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fm = 2 * math.sin(mid) + math.pi * math.cos(mid) - rhs
                if fm * (2 * math.sin(lo) + math.pi * math.cos(lo) - rhs) <= 0:
                    hi = mid
                else:
                    lo = mid
            sols.append(0.5 * (lo + hi))
    best = None
    for phi in sols:
        # must actually arrive at the far plate after half a period
        ph2 = arrival(phi)
        if ph2 is None or abs(ph2 - phi - math.pi) > 1e-3:
            continue
        eps = 1e-4
        a1, a2 = arrival(phi - eps), arrival(phi + eps)
        stable = a1 is not None and a2 is not None and abs((a2 - a1) / (2 * eps)) < 1.0
        vi = v0 + 2 * a * w * math.cos(phi)
        Ei = 0.5 * C.me * vi * vi / C.e
        if stable:
            best = (phi, Ei, True)
        elif best is None:
            best = (phi, Ei, False)
    return best


def _vaughan(E, p=MP):
    from picstudio.particles.see import vaughan
    return float(vaughan(np.array([E]), np.array([0.0]), p["dmax"], p["Emax"], p["E0"], p["ks"])[0])


def mp_model(V0, p=MP, periods=6, n0=2048, seed=3):
    """Two parallel plates, one driven at V0 sin(wt), both with Vaughan true-secondary emission."""
    m = new_model("1D-Z", "electrostatic")
    d = p["d"]
    m["domain"].update(z_min="0", z_max=str(d), nz="64")
    m["boundaries"]["z_min"]["voltage"] = f"{V0}*sin(2*pi*{p['f']}*t)"
    see = dict(see_enabled=True, see_electron="vaughan", see_delta_max=str(p["dmax"]), see_E_max=str(p["Emax"]),
               see_E_0=str(p["E0"]), see_smoothness=str(p["ks"]), see_elastic_peak="0", see_elastic_fraction="0",
               see_inelastic_fraction="0", see_true_T=str(p["E_emit"]), see_emission_law="normal")
    for side in ("z_min", "z_max"):
        m["boundaries"][side].update(see)
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["loaders"] = [{"name": "seed", "species": "e", "z0": str(0.05 * d), "z1": str(0.95 * d),
                     "density": "1e2", "ppc": str(max(1, n0 // 64)), "temperature": "1"}]
    steps_per = 1000
    n = periods * steps_per
    m["simulation"].update(dt=repr(1 / p["f"] / steps_per), n_steps=str(n), relativistic=False, seed=seed)
    return m, n


def mp_run(V0, p=MP, periods=6, n0=2048, seed=3):
    m, n = mp_model(V0, p, periods, n0, seed)
    sim = _sim(m)
    t, N = [0.0], [sim.species[0].w.sum()]
    for k in range(n):
        sim.step()
        if (k + 1) % 50 == 0:
            t.append(sim.t)
            N.append(sim.species[0].w.sum())
    return np.array(t), np.array(N)


def multipactor():
    p = MP
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    cases = (80.0, 120.0, 200.0, 300.0)
    # long enough for phase focusing to settle (slowest at 120 V, where |d phi'/d phi| is closest to 1),
    # short enough to keep the particle number below about 10^6
    periods = {80.0: 6, 120.0: 12, 200.0: 6, 300.0: 6}
    res = {}
    for V0 in cases:
        th = mp_theory(V0)
        t, N = mp_run(V0, periods=periods[V0])
        T = 1 / p["f"]
        # growth per RF period, from the numbers at whole periods over the last half of the run
        # (after phase focusing); within a period N jumps at the two impact phases
        nper = int(round(t[-1] / T))
        Np = np.interp(np.arange(nper + 1) * T, t, N)
        k = nper // 2
        rate = math.log(Np[-1] / Np[-1 - k]) / k if Np[-1] > 0 else -math.inf
        g_th = 2 * math.log(_vaughan(th[1])) if th and th[2] else float("nan")
        res[V0] = dict(theory=th, rate=rate, g_th=g_th)
        axs[0].semilogy(t / T, np.maximum(N / N[0], 1e-4), label=f"V0 = {V0:.0f} V")
        if th and th[2]:
            tt = np.array([nper - k, nper])
            axs[0].semilogy(tt, Np[-1 - k] / N[0] * np.exp(g_th * (tt - tt[0])), "k:", lw=1.2)
            rows.append(row(f"V0 = {V0:.0f} V: growth per period ln(N) (theory 2 ln delta(E_i), "
                            f"E_i = {th[1]:.0f} eV)", rate, g_th, 0.02))
        else:
            surv = Np[-1] / Np[0]
            r = row(f"V0 = {V0:.0f} V: no stable resonance, N(end)/N(0) (must decay, < 0.05)", surv, 0.0, 0.05,
                    absolute=True)
            rows.append(r)
    axs[0].set_xlabel("time (RF periods)")
    axs[0].set_ylabel("N / N(0)")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[0].set_title("electron number (dotted: theory slope)")
    Vs = np.linspace(20, 400, 120)
    Ei = [mp_theory(v) for v in Vs]
    axs[1].plot(Vs, [e[1] if e and e[2] else np.nan for e in Ei], "C0", label="impact energy, stable resonance")
    axs[1].axhline(p["E0"], color="0.6", ls=":")
    from picstudio.particles.see import vaughan
    E = np.linspace(1, 1200, 400)
    dl = vaughan(E, 0 * E, p["dmax"], p["Emax"], p["E0"], p["ks"])
    Ecross = E[np.argmax(dl > 1)]
    axs[1].axhline(Ecross, color="C3", ls="--", label=f"delta = 1 at {Ecross:.0f} eV")
    for V0 in cases:
        axs[1].plot(V0, res[V0]["theory"][1] if res[V0]["theory"] else np.nan, "ko")
    axs[1].set_xlabel("RF amplitude V0 (V)")
    axs[1].set_ylabel("impact energy (eV)")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    axs[1].set_title(f"first-order resonance, f = {p['f'] / 1e9:g} GHz, d = {p['d'] * 1e3:g} mm")
    fig.tight_layout()
    notes = ("Two parallel plates (gap d = 1.5 mm, f = 1 GHz, one plate driven with V0 sin wt), both with Vaughan "
             "true-secondary emission (delta_max = 2 at 300 eV, E_0 = 12.5 eV, no backscattering) and cold "
             "emission normal to the surface at 2 eV, the model of Hatch & Williams (Phys. Rev. 89, 1953 / 112, "
             "1958), Vaughan (IEEE Trans. Electron Devices 35, 1172, 1988) and Kishek et al. (Phys. Plasmas 5, "
             "2120, 1998). In the single-particle theory a stable first-order resonance at impact energy E_i "
             "multiplies the electron number by delta(E_i)^2 per RF period. The PIC runs start from 2048 thermal "
             "electrons with negligible space charge; the growth rate is fitted over the last half of the run, "
             "after phase focusing. Below the voltage of the stable resonance (or with delta(E_i) < 1) the "
             "population must decay.")
    return record("37_see_multipactor", "Two-surface multipactor vs Hatch-Williams / Vaughan resonance theory",
                  rows, fig, notes)


# ---------------------------------------------------------------------------------------------
# 38. plasma sheath with secondary emission: VEXPACE vs EDIPIC (+ Hobbs-Wesson)
# ---------------------------------------------------------------------------------------------
def sheath_model(gamma, ref, dt_factor=1, seed=7):
    """The EDIPIC problem: a collisionless H plasma slab between a symmetry plane (z = 0, zero field,
    specular reflection) and a grounded absorbing wall (z = L) emitting true secondaries with the
    constant yield gamma (EDIPIC emission law, T = 1 eV)."""
    s = ref["params"]
    info = ref["cases"]["0.00"]["info"]
    x = np.array(ref["cases"]["0.00"]["profiles"][0])[:, 0]        # EDIPIC nodes
    ncell = len(x) - 1
    L = float(x[-1] - x[0])
    m = new_model("1D-Z", "electrostatic")
    m["domain"].update(z_min="0", z_max=repr(L), nz=str(ncell))
    m["boundaries"]["z_min"].update(field="neumann", particles="reflect")
    m["boundaries"]["z_max"].update(field="conductor", voltage="0", particles="absorb")
    if gamma > 0:
        m["boundaries"]["z_max"].update(see_enabled=True, see_electron="constant", see_const_true=str(gamma),
                                        see_const_E_min="0", see_const_E_max="1e4", see_true_T=str(s["T_see"]),
                                        see_emission_law="edipic")
    else:     # count the wall fluxes with the SEE module, without emission
        m["boundaries"]["z_max"].update(see_enabled=True, see_electron="off")
    m["species"] = [{"name": "e", "preset": "electron"},
                    {"name": "i", "preset": "custom", "charge": "1", "mass": repr(s["amu"] * 1.660565e-27)}]
    m["loaders"] = [{"name": "pe", "species": "e", "z0": "0", "z1": repr(L), "density": repr(s["n"]),
                     "ppc": str(s["ppc"]), "temperature": str(s["Te"])},
                    {"name": "pi", "species": "i", "z0": "0", "z1": repr(L), "density": repr(s["n"]),
                     "ppc": str(s["ppc"]), "temperature": str(s["Ti"])}]
    dt = info["dt_ps"] * 1e-12 * dt_factor
    m["simulation"].update(dt=repr(dt), n_steps=str(int(round(s["t_ns"] * 1e-9 / dt))), relativistic=False,
                           seed=seed)
    return m, L


def sheath_run(gamma, ref, dt_factor=1, seed=7):
    s = ref["params"]
    m, L = sheath_model(gamma, ref, dt_factor, seed)
    sim = _sim(m)
    g = sim.grid
    win = max(1, int(round(s["avg_steps"] / dt_factor)))          # same averaging window as EDIPIC
    zp = np.array(s["probes_mm"]) * 1e-3
    out = dict(t_ns=[], phi=[], rate_e=[], rate_i=[], rate_emit=[], z=g.z.copy(), prof={})
    acc = np.zeros(len(zp))
    snaps = [round(t * 1e-9 / sim.dt) for t in s["snaps_ns"]]
    c0 = sim.see.counts[0].copy()
    prof_acc, nprof = np.zeros_like(sim.phi), 0
    for k in range(sim.n_steps):
        sim.step()
        acc += np.interp(zp, g.z, sim.phi)
        if (k + 1) % win == 0:
            c = sim.see.counts[0] - c0
            c0 = sim.see.counts[0].copy()
            tw = win * sim.dt
            out["t_ns"].append(sim.t * 1e9)
            out["phi"].append(acc / win)
            out["rate_e"].append(c[0] / tw)
            out["rate_i"].append(c[4] / tw)
            out["rate_emit"].append((c[3] + c[5]) / tw)
            acc[:] = 0
        if sim.t > (2.0 / 3.0) * s["t_ns"] * 1e-9:
            prof_acc += sim.phi
            nprof += 1
        if (k + 1) in snaps:
            out["prof"][k + 1] = sim.phi.copy()
    for key in ("t_ns", "phi", "rate_e", "rate_i", "rate_emit"):
        out[key] = np.array(out[key])
    out["phi_avg"] = prof_acc / nprof
    return out


SHEATH_SEEDS = (7, 11, 23, 31, 43, 59, 71, 97)
# At gamma = 0.75 the electron flux Gamma_i / (1 - yield) amplifies the sampling noise of the yield four times,
# so both codes average 12 more runs there.
SHEATH_EXTRA_SEEDS = {0.75: tuple(range(1017, 1205, 17))}


def _edipic_ensemble(c, t0):
    """Per-seed EDIPIC averages over t > t0: probe potentials, and wall rates in m^-2 s^-1."""
    runs = c.get("seeds") or {"0": c}
    F, G = [], []
    for r in runs.values():
        F.append(np.array(r["phi_probes"])[np.array(r["t_ns"]) > t0].mean(0))
        sw = np.array(r["wall_t_ns"]) > t0
        G.append([np.array(r[k])[sw].mean() * 1e9 for k in ("rate_e", "rate_i", "rate_emit")])
    return np.array(F), np.array(G)


def _sheath_job(args):
    g, sd = args
    ref = json.load(open(os.path.join(REF, "edipic_see_sheath.json")))
    return sheath_run(g, ref, seed=sd)


def sheath(seeds=SHEATH_SEEDS, workers=None):
    """Ensemble averages over independent runs (random seeds) in both codes: one run of this decaying,
    fluctuating slab scatters by 2-4 % in the sheath potential, more than the 2 % being checked."""
    from concurrent.futures import ProcessPoolExecutor
    ref = json.load(open(os.path.join(REF, "edipic_see_sheath.json")))
    s = ref["params"]
    workers = workers or min(4, os.cpu_count() or 1)
    seeds_of = {g: tuple(seeds) + SHEATH_EXTRA_SEEDS.get(g, ()) for g in s["gammas"]}
    jobs = [(g, sd) for g in s["gammas"] for sd in seeds_of[g]]
    if workers > 1:
        # spawn: the parent may already run Numba's OpenMP threads, which must not be forked
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            allruns = dict(zip(jobs, ex.map(_sheath_job, jobs)))
    else:
        allruns = {j: _sheath_job(j) for j in jobs}
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    t0 = (2.0 / 3.0) * s["t_ns"]
    pm = np.array(s["probes_mm"])
    i_mid, i_18 = 0, list(pm).index(18.0)
    for j, g in enumerate(s["gammas"]):
        c = ref["cases"][f"{g:.2f}"]
        Fe_s, Ge_s = _edipic_ensemble(c, t0)
        runs = [allruns[(g, sd)] for sd in seeds_of[g]]
        o = runs[0]
        sv = o["t_ns"] > t0
        Fv_s = np.array([r["phi"][sv].mean(0) for r in runs])
        Gv_s = np.array([[r[k][sv].mean() for k in ("rate_e", "rate_i", "rate_emit")] for r in runs])
        Fe, Fv, Ge, Gv = Fe_s.mean(0), Fv_s.mean(0), Ge_s.mean(0), Gv_s.mean(0)
        ne = len(Fe_s)
        tag = f"gamma = {g:.2f}"
        rows.append(row(f"{tag}: midplane potential (V)", Fv[i_mid], Fe[i_mid], 0.02))
        # near the wall the potential itself goes to zero (and to a minimum below zero above gamma_c), so its
        # difference is measured against the whole plasma-to-wall potential drop
        r = row(f"{tag}: potential 1.7 mm from the wall, in the sheath: VEXPACE - EDIPIC, as a fraction of the "
                f"midplane potential (EDIPIC {Fe[i_18]:.2f} V)", (Fv[i_18] - Fe[i_18]) / Fe[i_mid], 0.0, 0.02,
                absolute=True)
        rows.append(r)
        rows.append(row(f"{tag}: ion flux to the wall (m^-2 s^-1)", Gv[1], Ge[1], 0.02))
        rows.append(row(f"{tag}: electron flux to the wall (m^-2 s^-1)", Gv[0], Ge[0], 0.02))
        if g > 0:
            rows.append(row(f"{tag}: emitted flux / incident electron flux", Gv[2] / Gv[0], Ge[2] / Ge[0], 0.02))
        col = f"C{j}"
        te = np.array(c["t_ns"])
        e_mid = np.mean([np.array(r["phi_probes"])[:, i_mid] for r in (c.get("seeds") or {"0": c}).values()], 0)
        v_mid = np.mean([r["phi"][:, i_mid] for r in runs], 0)
        axs[0].plot(te, e_mid, color=col, lw=1, alpha=0.6)
        axs[0].plot(o["t_ns"], v_mid, color=col, ls="--", lw=1.4, label=f"gamma = {g:.2f}")
        phi_avg = np.mean([r["phi_avg"] for r in runs], 0)
        axs[1].errorbar(pm, Fe, yerr=Fe_s.std(0, ddof=1) / math.sqrt(ne), fmt="o", color=col, mfc="none", capsize=2)
        axs[1].plot(o["z"] * 1e3, phi_avg, color=col, lw=1.2, label=f"gamma = {g:.2f}")
        e_rate = np.mean([np.array(r["rate_e"]) for r in (c.get("seeds") or {"0": c}).values()], 0) * 1e9
        axs[2].plot(np.array(c["wall_t_ns"]), e_rate, color=col, lw=1, alpha=0.6)
        axs[2].plot(o["t_ns"], np.mean([r["rate_e"] for r in runs], 0), color=col, ls="--", lw=1.4)
        if g == 0.0:
            i_rate = np.mean([np.array(r["rate_i"]) for r in (c.get("seeds") or {"0": c}).values()], 0) * 1e9
            axs[2].plot(np.array(c["wall_t_ns"]), i_rate, color="k", lw=1, alpha=0.6)
            axs[2].plot(o["t_ns"], np.mean([r["rate_i"] for r in runs], 0), color="k", ls="--", lw=1.4,
                        label="ions (gamma = 0)")
        # Hobbs & Wesson (1967): emission saturates (space-charge-limited, virtual cathode in front of the
        # wall) above gamma_c = 1 - 8.3 sqrt(me/mi) (0.81 for hydrogen)
        near = o["z"] > o["z"][-1] - 1.0e-3
        if g in (0.75, 0.9):
            phimin = phi_avg[near].min()
            gc = 1 - 8.3 * math.sqrt(C.me / (s["amu"] * 1.660565e-27))
            if g > gc:
                r = row(f"{tag} > gamma_c = {gc:.2f}: min potential within 1 mm of wall < 0 (virtual cathode)",
                        phimin, 0.0, 0.0, absolute=True)
                r["passed"] = bool(phimin < 0)
            else:
                r = row(f"{tag} < gamma_c = {gc:.2f}: no potential minimum below the wall (min >= 0)",
                        phimin, 0.0, 0.0, absolute=True)
                r["passed"] = bool(phimin >= -1e-3 * Fv[i_mid])
            rows.append(r)
    axs[0].set_xlabel("t (ns)")
    axs[0].set_ylabel("potential near the midplane, z = 1 mm (V)")
    axs[0].set_title("solid: EDIPIC, dashed: VEXPACE")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("z (mm)  (wall at the right)")
    axs[1].set_ylabel("potential (V), t = 200-300 ns")
    axs[1].set_title("lines: VEXPACE profile, circles: EDIPIC probes (± s.e.m.)")
    axs[2].set_xlabel("t (ns)")
    axs[2].set_ylabel("flux to the wall (m^-2 s^-1)")
    axs[2].set_title("electron flux (colours), ion flux (black)")
    axs[2].set_yscale("log")
    axs[2].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    notes = ("The same problem in both codes, with EDIPIC's own mesh (212 cells, 5 per Debye length) and time step "
             "(3.5 ps): a collisionless hydrogen plasma slab (n = 1e16 m^-3, Te = 20 eV, Ti = 2 eV, 200 particles "
             "per cell) between a symmetry plane (zero field, specular reflection) and a grounded absorbing wall "
             "that emits true secondaries with a constant yield gamma (T = 1 eV, EDIPIC emission law). The slab "
             "decays as ions reach the wall; values are averaged over 200-300 ns (EDIPIC: its 1.8 ns diagnostic "
             f"windows) and then over {len(seeds)} independent runs (random seeds) in each code, "
             f"{len(seeds_of[0.75])} at gamma = 0.75, because a single "
             "run scatters by 2-4 % in the sheath potential and 1-2 % in the wall fluxes. Curves show the "
             "ensemble means. Above the critical yield of Hobbs & Wesson (Plasma Phys. 9, 85, 1967), gamma_c = "
             "1 - 8.3 sqrt(me/mi) = 0.81 for hydrogen, emission becomes space-charge limited and a potential minimum "
             "(virtual cathode) forms in front of the wall; below it the potential falls monotonically to the wall. "
             "Checked: midplane potential, the potential inside the sheath (its difference as a fraction of the "
             "plasma-to-wall potential drop, since the value itself is close to zero there), the wall fluxes and "
             "the effective emission ratio.")
    return record("38_see_sheath_edipic", "Plasma sheath with secondary emission: VEXPACE vs EDIPIC (+ Hobbs-Wesson)",
                  rows, fig, notes)


# ---------------------------------------------------------------------------------------------
# 40. two-surface multipactor: VEXPACE vs EDIPIC
# ---------------------------------------------------------------------------------------------
def mp_edipic_model(V0, all_types, periods, refine=1, ref=None, ppc=None, seed=3):
    """The plates of benchmark 37 with EDIPIC's emission law, as in the EDIPIC reference runs."""
    p = (ref or json.load(open(os.path.join(REF, "edipic_see_multipactor.json"))))["params"]
    m, n = mp_model(V0, periods=periods, n0=p["cells"] * (ppc or p["ppc"]), seed=seed)
    m["loaders"][0].update(z0="0", z1=str(p["d"]), density=repr(p["n"]), temperature=repr(p["T0"]))
    m["simulation"].update(dt=repr(p["dt_ps"] * 1e-12 / refine), n_steps=str(n * refine))
    for side in ("z_min", "z_max"):
        m["boundaries"][side].update(see_emission_law="edipic", see_true_T=repr(p["T_see"]))
        if all_types:
            m["boundaries"][side].update(see_elastic_peak="0.55", see_elastic_fraction="0.03",
                                         see_inelastic_fraction="0.07")
    return m, n * refine


def _mp_edipic_job(args):
    V0, all_types, periods, refine, seed = args
    m, n = mp_edipic_model(V0, all_types, periods, refine, seed=seed)
    sim = _sim(m)
    N = [sim.species[0].w.sum()]
    for k in range(n):
        sim.step()
        if (k + 1) % (20 * refine) == 0:
            N.append(sim.species[0].w.sum())
    return np.array(N) / N[0]


def multipactor_edipic(seeds=(21, 22, 23, 24), workers=None):
    from concurrent.futures import ProcessPoolExecutor
    ref = json.load(open(os.path.join(REF, "edipic_see_multipactor.json")))
    cases = ref["cases"]
    jobs = [(c["V0"], c["all_types"], c["periods"], c["refine"], sd) for c in cases for sd in seeds]
    # spawn: the parent may already run Numba's OpenMP threads, which must not be forked
    with ProcessPoolExecutor(workers or min(4, os.cpu_count() or 1),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_mp_edipic_job, jobs))
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    panel = {(200.0, False): 0, (200.0, True): 1}
    for i, c in enumerate(cases):
        Nv = np.array(res[i * len(seeds):(i + 1) * len(seeds)])
        Ne = np.array(c["N"])
        per, types = c["periods"], "all three emission types" if c["all_types"] else "true secondaries only"
        tag = f"V0 = {c['V0']:.0f} V, {types}, dt = {ref['params']['dt_ps'] / c['refine']:g} ps"
        end = [N[:, -1].mean() for N in (Nv, Ne)]
        if min(end) > 1:
            # mean growth factor per RF period after the first period, in which the initial electrons are lost
            g = [np.exp(np.mean(np.log(N[:, -1] / N[:, 50])) / (per - 1)) for N in (Nv, Ne)]
            rows.append(row(f"{tag}: growth factor per RF period", *g, 0.02))
        else:
            rows.append(row(f"{tag}: dies out, N(end)/N(0) VEXPACE - EDIPIC", end[0] - end[1], 0.0, 0.02,
                            absolute=True))
        if c["refine"] == 1:
            ax = axs[panel.get((c["V0"], c["all_types"]), 2)]
            t = np.arange(Ne.shape[1]) / 50.0
            k = len(ax.lines)
            label = f"{c['V0']:.0f} V " if ax is axs[2] else ""
            ax.semilogy(t, np.maximum(Ne.mean(0), 1e-4), color=f"C{k // 2}", lw=3.5, alpha=0.4,
                        label=label + "EDIPIC")
            ax.semilogy(t, np.maximum(Nv.mean(0), 1e-4), color=f"C{k // 2}", lw=1.2, label=label + "VEXPACE")
    for ax, title in zip(axs, ("200 V, true secondaries only", "200 V, all three emission types",
                               "120 V (true only), 80 V and 300 V (all types)")):
        ax.set_title(title)
        ax.set_xlabel("time (RF periods)")
        ax.set_ylabel("N / N(0)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axs[2].set_ylim(1e-2, None)
    fig.tight_layout()
    notes = ("The same two-plate multipactor in both codes: gap 1.5 mm, one plate driven with V0 sin wt at 1 GHz, "
             "Vaughan yield (delta_max = 2 at 300 eV), true secondaries with EDIPIC's emission law and a mean "
             "energy of 2 eV; 'all three emission types' adds elastic and inelastic backscattering. Space charge "
             f"is negligible. Means of {len(seeds)} independent runs in each code, 12800 initial electrons per "
             "run. EDIPIC's RF voltage is a small addition to its source (benchmarks/edipic_compare/README.md). "
             "The figure shows the 1 ps runs. With a four times smaller time step (and mesh in EDIPIC) the "
             "difference between the codes shrinks, mostly because EDIPIC's result changes.")
    return record("40_see_multipactor_edipic", "Two-surface multipactor: VEXPACE vs EDIPIC", rows, fig, notes)
