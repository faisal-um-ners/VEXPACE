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

    python benchmarks/run_all.py see_yields see_ion see_multipactor see_sheath
"""
from __future__ import annotations

import json
import math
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


def yields():
    tab = np.loadtxt(os.path.join(REF, "edipic_see_coefficients.csv"), delimiter=",")
    energies = (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 600.0, 1000.0, 2000.0)
    see = dict(see_electron="vaughan", see_emission_law="lambertian")
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for k, ang in enumerate((0.0, 45.0, 70.0)):
        t = tab[tab[:, 0] == ang]
        meas = np.array([_yield_run(E, ang, see, seed=11 + j)[:3] for j, E in enumerate(energies)])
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
        err = np.abs(meas - ref).max()
        tot = np.abs(meas.sum(1) - ref.sum(1)).max()
        rows.append(row(f"{ang:.0f} deg: max |channel yield - EDIPIC| (10 energies)", err, 0, 0.02,
                        absolute=True))
        rows.append(row(f"{ang:.0f} deg: max |total yield - EDIPIC|", tot, 0, 0.03, absolute=True))
        i300 = energies.index(300.0)
        rows.append(row(f"{ang:.0f} deg: total yield at 300 eV", meas[i300].sum(), ref[i300].sum(), 0.02))
    # emitted spectra of true secondaries: exact moments of each emission law
    T = 3.0
    for law, Emean, cmean in (("lambertian", 2 * T, 2.0 / 3.0), ("edipic", 1.5 * T, math.pi / 4)):
        sim = _sim(_beam_model(100.0, 0.0, dict(see_electron="constant", see_const_true="1",
                                                see_true_T=str(T), see_emission_law=law)))
        for _ in range(3):      # every beam electron has struck the wall; secondaries move away (-z)
            sim.step()
        u0, u1, u2 = _emitted(sim)
        E = 0.5 * C.me * (u0 ** 2 + u1 ** 2 + u2 ** 2) / C.e
        cos = -u0 / np.sqrt(u0 ** 2 + u1 ** 2 + u2 ** 2)
        rows.append(row(f"{law} law: mean energy of true secondaries / T", E.mean() / T, Emean / T, 0.02))
        rows.append(row(f"{law} law: mean cos(emission angle)", cos.mean(), cmean, 0.02))
    fig.suptitle("Electron-induced SEE: VEXPACE PIC beams (20 000 macro-electrons each) vs EDIPIC yield functions")
    fig.tight_layout()
    notes = ("Each marker is a VEXPACE run in which 20 000 cold macro-electrons of the given energy strike "
             "a grounded wall; the yields are counted by the SEE module. Lines are EDIPIC's own yield "
             "functions (Coeff_SEE_Elastic/Inelastic/True, Vaughan 1989 with EDIPIC's elastic peak), "
             "tabulated by EDIPIC 1D with the same parameters (delta_max = 2, E_max = 300 eV, E_0 = 12.5 eV, "
             "k_s = 1, elastic 2/10/0.55/14 eV/0.03, inelastic 0.07). Statistical error of one marker is "
             "about 0.004. The last rows check the energy and angle moments of the emitted spectra: "
             "Lambertian / flux-Maxwellian <E> = 2T, <cos> = 2/3; EDIPIC law <E> = 1.5T, <cos> = pi/4.")
    return record("35_see_yields_edipic", "SEE yields and spectra vs EDIPIC (Vaughan model, 3 channels)",
                  rows, fig, notes)


# ---------------------------------------------------------------------------------------------
# 36. ion-induced emission
# ---------------------------------------------------------------------------------------------
def ion_gamma():
    rows = []
    gamma, Emin = 0.35, 100.0
    out = {}
    for E_ion in (500.0, 50.0):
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


def mp_run(V0, p=MP, periods=6, n0=256, seed=3):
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
    res = {}
    for V0 in cases:
        th = mp_theory(V0)
        t, N = mp_run(V0)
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
                            f"E_i = {th[1]:.0f} eV)", rate, g_th, 0.05))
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
             "multiplies the electron number by delta(E_i)^2 per RF period. The PIC runs start from 256 thermal "
             "electrons with negligible space charge; the growth rate is fitted over the last half of the run, "
             "after phase focusing. Below the voltage of the stable resonance (or with delta(E_i) < 1) the "
             "population must decay.")
    return record("37_see_multipactor", "Two-surface multipactor vs Hatch-Williams / Vaughan resonance theory",
                  rows, fig, notes)


# ---------------------------------------------------------------------------------------------
# 38. plasma sheath with secondary emission: VEXPACE vs EDIPIC (+ Hobbs-Wesson)
# ---------------------------------------------------------------------------------------------
def sheath_model(gamma, ref, dt_factor=1):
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
                           seed=7)
    return m, L


def sheath_run(gamma, ref, dt_factor=1):
    s = ref["params"]
    m, L = sheath_model(gamma, ref, dt_factor)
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


def sheath():
    ref = json.load(open(os.path.join(REF, "edipic_see_sheath.json")))
    s = ref["params"]
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    t0 = (2.0 / 3.0) * s["t_ns"]
    pm = np.array(s["probes_mm"])
    i_mid, i_18 = 0, list(pm).index(18.0)
    for j, g in enumerate(s["gammas"]):
        c = ref["cases"][f"{g:.2f}"]
        te = np.array(c["t_ns"])
        se = te > t0
        o = sheath_run(g, ref)
        sv = o["t_ns"] > t0
        Fe = np.array(c["phi_probes"])[se].mean(0)
        Fv = o["phi"][sv].mean(0)
        Ge = {k: np.array(c[k])[np.array(c["wall_t_ns"]) > t0].mean() * 1e9 for k in ("rate_e", "rate_i", "rate_emit")}
        Gv = {k: o[k][sv].mean() for k in ("rate_e", "rate_i", "rate_emit")}
        rows.append(row(f"gamma = {g:.2f}: midplane potential (V)", Fv[i_mid], Fe[i_mid], 0.06))
        rows.append(row(f"gamma = {g:.2f}: potential 1.7 mm from the wall, in the sheath (V)", Fv[i_18], Fe[i_18], 0.08))
        rows.append(row(f"gamma = {g:.2f}: ion flux to the wall (m^-2 s^-1)", Gv["rate_i"], Ge["rate_i"], 0.08))
        rows.append(row(f"gamma = {g:.2f}: electron flux to the wall (m^-2 s^-1)", Gv["rate_e"], Ge["rate_e"], 0.08))
        col = f"C{j}"
        axs[0].plot(te, np.array(c["phi_probes"])[:, i_mid], color=col, lw=1, alpha=0.6)
        axs[0].plot(o["t_ns"], o["phi"][:, i_mid], color=col, ls="--", lw=1.4, label=f"gamma = {g:.2f}")
        axs[1].plot(pm, Fe, "o", color=col, mfc="none")
        axs[1].plot(o["z"] * 1e3, o["phi_avg"], color=col, lw=1.2, label=f"gamma = {g:.2f}")
        axs[2].plot(np.array(c["wall_t_ns"]), np.array(c["rate_e"]) * 1e9, color=col, lw=1, alpha=0.6)
        axs[2].plot(o["t_ns"], o["rate_e"], color=col, ls="--", lw=1.4)
        if g == 0.0:
            axs[2].plot(np.array(c["wall_t_ns"]), np.array(c["rate_i"]) * 1e9, color="k", lw=1, alpha=0.6)
            axs[2].plot(o["t_ns"], o["rate_i"], color="k", ls="--", lw=1.4, label="ions (gamma = 0)")
        # Hobbs & Wesson (1967): emission saturates (space-charge-limited, virtual cathode in front of the
        # wall) above gamma_c = 1 - 8.3 sqrt(me/mi) (0.81 for hydrogen)
        near = o["z"] > o["z"][-1] - 1.0e-3
        if g in (0.75, 0.9):
            phimin = o["phi_avg"][near].min()
            gc = 1 - 8.3 * math.sqrt(C.me / (s["amu"] * 1.660565e-27))
            if g > gc:
                r = row(f"gamma = {g:.2f} > gamma_c = {gc:.2f}: min potential within 1 mm of wall < 0 (virtual cathode)",
                        phimin, 0.0, 0.0, absolute=True)
                r["passed"] = bool(phimin < 0)
            else:
                r = row(f"gamma = {g:.2f} < gamma_c = {gc:.2f}: no potential minimum below the wall (min >= 0)",
                        phimin, 0.0, 0.0, absolute=True)
                r["passed"] = bool(phimin >= -1e-3 * Fv[i_mid])
            rows.append(r)
    axs[0].set_xlabel("t (ns)")
    axs[0].set_ylabel("potential near the midplane, z = 1 mm (V)")
    axs[0].set_title("solid: EDIPIC, dashed: VEXPACE")
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("z (mm)  (wall at the right)")
    axs[1].set_ylabel("potential (V), t = 200-300 ns")
    axs[1].set_title("lines: VEXPACE profile, circles: EDIPIC probes")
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
             "windows). Above the critical yield of Hobbs & Wesson (Plasma Phys. 9, 85, 1967), gamma_c = "
             "1 - 8.3 sqrt(me/mi) = 0.81 for hydrogen, emission becomes space-charge limited and a potential minimum "
             "(virtual cathode) forms in front of the wall; below it the potential falls monotonically to the wall. "
             "Checked: midplane potential, the potential inside the sheath and the wall fluxes. In the presheath "
             "(probes at 10 and 15 mm, circles in the middle panel) the decaying slab carries ion-acoustic "
             "fluctuations and the two single runs differ by up to about 12 % there at gamma >= 0.75.")
    return record("38_see_sheath_edipic", "Plasma sheath with secondary emission: VEXPACE vs EDIPIC (+ Hobbs-Wesson)",
                  rows, fig, notes)
