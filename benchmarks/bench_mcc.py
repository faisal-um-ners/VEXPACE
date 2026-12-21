"""Benchmarks of the PIC-MCC (electrostatic_mcc) solver.

    python benchmarks/bench_mcc.py            # analytic checks, 1D-Z / 2D-ZY / 2D-RZ
    PIC1D_RESULT=pic1d.json python benchmarks/bench_mcc.py   # plus the cross-check vs pic1d.py

Writes benchmarks/results/mcc/MCC_REPORT.md, mcc_results.json and figures.

M1  electron collision probability per step, constant cross section       (analytic)
M2  mean fractional energy loss per elastic collision 2 m M / (m + M)^2   (analytic)
M3  energy and charge bookkeeping of excitation / ionization in argon     (exact)
M4  ion-neutral collision probability of ions at rest, constant sigma     (analytic integral)
M5  Ar+ thermalization in Ar by charge exchange: <K> -> 3/2 k T_gas        (analytic)
M6  solver electrostatic_mcc with no colliding species == electrostatic   (bitwise)
M7  gas-filled crossed-field diode vs the independent 1D code pic1d.py     (cross-code)
M8  1D He capacitive discharge, Turner et al. (2013) case 1                 (community benchmark;
    run bench_mcc_ccp.py first, M8 reads its result)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

from common import C, RESULTS, Simulation, new_model, plt  # noqa: F401

OUT = os.path.join(RESULTS, "mcc")
os.makedirs(OUT, exist_ok=True)
GEOMS = ("1D-Z", "2D-ZY", "2D-RZ")
KB = 1.380649e-23
QE = C.e
M_AR = 39.948 * C.amu
rows = []          # (id, title, case, value, reference, error text, pass)
extra = {}


def check(bid, title, case, val, ref, tol_rel=None, tol_abs=None):
    if tol_rel is not None:
        err = (val - ref) / ref
        ok = abs(err) <= tol_rel
        etxt = f"{100 * err:+.2f} %"
    else:
        err = abs(val - ref)
        ok = err <= tol_abs
        etxt = f"{err:.2e}"
    rows.append(dict(id=bid, title=title, case=case, value=float(val), reference=float(ref), error=etxt,
                     passed=bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {bid} {case}: {val:.6g} vs {ref:.6g} ({etxt})", flush=True)


def const_gas(sigma_e=0.0, sigma_ion_bs=0.0, M_amu=39.948):
    """Gas folder with energy-independent cross sections (elastic and ion backscatter only)."""
    d = tempfile.mkdtemp(prefix="vexpace_mcc_gas_")
    e = np.geomspace(1e-4, 1e5, 50)
    np.savetxt(os.path.join(d, "electron_scattering.dat"), np.c_[e, np.full_like(e, sigma_e)])
    np.savetxt(os.path.join(d, "ionization.dat"), np.c_[e, np.zeros_like(e)])
    np.savetxt(os.path.join(d, "ion_scattering.dat"), np.c_[e, np.zeros_like(e)])
    np.savetxt(os.path.join(d, "ion_back_scatter.dat"), np.c_[e, np.full_like(e, sigma_ion_bs)])
    with open(os.path.join(d, "gas.json"), "w") as f:
        json.dump({"gas": "const", "M_amu": M_amu, "E_iz": 1e9, "excitations": []}, f)
    return d


def box(geom, L=1e-2, n=8):
    """Closed box, all walls grounded conductors, particles reflected, MCC on."""
    m = new_model(geom, "electrostatic_mcc", f"mcc box {geom}")
    m["domain"].update(z_min="0", z_max=str(L), nz=str(n))
    if geom != "1D-Z":
        m["domain"].update(y_min="0", y_max=str(L), ny=str(n))
    for s in ("z_min", "z_max", "y_min", "y_max"):
        m["boundaries"][s].update(field="conductor", voltage="0", particles="reflect")
    if geom == "2D-RZ":
        m["boundaries"]["y_min"].update(field="axis", particles="reflect")
    m["objects"] = [{"name": "gas", "shape": "rectangle", "material": "vacuum", "z0": "0", "z1": str(L),
                     "y0": "0", "y1": str(L)}]
    m["simulation"].update(relativistic=False, mcc_temperature="300", mcc_electron_species="",
                           mcc_ion_species="", seed=7)
    m["diagnostics"].update(history_every="1000000", field_every="1000000", particle_every="1000000",
                            live_every="1000000")
    return m


def loader(species, L, density, ppc, drift=("0", "0", "0"), temperature="0"):
    return dict(name=species, species=species, z0="0", z1=str(L), y0="0", y1=str(L), density=str(density),
                ppc=str(ppc), temperature=temperature, drift=list(drift))


def make_sim(m):
    return Simulation(m, out_dir=None, write_output=False, log=lambda s: None)


def kinetic(sp):
    uu = sp.u0 ** 2 + sp.u1 ** 2 + sp.u2 ** 2
    return float(np.dot(sp.w, 0.5 * sp.m * uu))


# ----------------------------------------------------------------------------------------------
def m1_m2_electron_rate_and_recoil():
    title1 = "Electron collision probability per step (constant sigma)"
    title2 = "Elastic energy loss per collision 2mM/(m+M)^2"
    sig, p_pa, eps0 = 1.0e-19, 50.0, 10.0
    gas = const_gas(sigma_e=sig)
    v0 = np.sqrt(2 * eps0 * QE / C.me)
    n_g = p_pa / (KB * 300.0)
    for geom in GEOMS:
        m = box(geom)
        m["simulation"].update(mcc_gas="custom", mcc_gas_dir=gas, mcc_pressure=str(p_pa), mcc_pressure_unit="Pa",
                               mcc_electron_species="electrons", mcc_excitation=False, mcc_ionization=False,
                               dt="2e-11", n_steps="40")
        m["species"] = [{"name": "electrons", "preset": "electron"}]
        m["loaders"] = [loader("electrons", 1e-2, 1e6, 12000 if geom == "1D-Z" else 1500,
                               drift=(str(v0), "0", "0"))]
        sim = make_sim(m)
        sp = sim.sp_by_name["electrons"]
        N = sp.n
        nsteps = 40
        for _ in range(nsteps):
            sim.step()
        s = sim.mcc.summary()
        ev = s["macro_events"]["elastic"]
        P = -np.expm1(-n_g * sig * v0 * sim.dt)
        meas = ev / (N * nsteps)
        sd = np.sqrt(N * nsteps * P * (1 - P)) / (N * nsteps)
        check("M1", title1, f"{geom}: collisions / (particle step), {ev} events", meas, P,
              tol_rel=max(0.02, 4 * sd / P))
        # mean energy lost per elastic collision / K before (K changes by <1e-3 over the run)
        frac = s["energy_lost_J"]["elastic_recoil"] / (s["real_events"]["elastic"] * eps0 * QE)
        ref = 2 * C.me * M_AR / (C.me + M_AR) ** 2
        check("M2", title2, f"{geom}: <dK/K> per elastic collision", frac, ref, tol_rel=0.03)
    shutil.rmtree(gas, ignore_errors=True)


def m3_energy_bookkeeping():
    title = "Energy and charge bookkeeping, e-Ar excitation + ionization"
    for geom in GEOMS:
        m = box(geom)
        m["simulation"].update(mcc_gas="Ar", mcc_pressure="1", mcc_pressure_unit="Torr",
                               mcc_electron_species="electrons", mcc_ion_species="Ar+", dt="1e-11", n_steps="60")
        m["species"] = [{"name": "electrons", "preset": "electron"}, {"name": "Ar+", "preset": "Ar+"}]
        v0 = np.sqrt(2 * 200.0 * QE / C.me)
        m["loaders"] = [loader("electrons", 1e-2, 1e6, 200 if geom == "1D-Z" else 4, drift=(str(v0), "0", "0"))]
        sim = make_sim(m)
        e, ion = sim.sp_by_name["electrons"], sim.sp_by_name["Ar+"]
        K0, ne0, ni0 = kinetic(e), e.n, ion.n
        q0 = e.q * e.w.sum() + ion.q * ion.w.sum()
        # push in zero field (the density is too low for space charge to matter) and collide
        for _ in range(60):
            sim.step()
        s = sim.mcc.summary()
        lost = sum(s["energy_lost_J"].values())
        K1 = kinetic(e)
        # the push adds the (tiny) field work; compare with the collisional loss
        check("M3", title, f"{geom}: (K0 - K1 - losses) / losses", (K0 - K1 - lost) / lost, 0.0, tol_abs=2e-3)
        q1 = e.q * e.w.sum() + ion.q * ion.w.sum()
        check("M3", title, f"{geom}: births e = births ion = ionizations ({s['macro_events']['ionization']})",
              float((e.n - ne0) - (ion.n - ni0)), 0.0, tol_abs=0)
        check("M3", title, f"{geom}: net charge change / e", abs(q1 - q0) / QE, 0.0, tol_abs=1e-3 * abs(q0) / QE)


def m4_ion_rate():
    title = "Ion-neutral collision probability of ions at rest (constant sigma)"
    sig, p_pa, T = 5.0e-19, 100.0, 300.0
    gas = const_gas(sigma_ion_bs=sig)
    n_g = p_pa / (KB * T)
    vth = np.sqrt(KB * T / M_AR)
    dt = 2e-9
    # expected P = E[1 - exp(-n sigma g dt)], g Maxwellian speed of the neutral (ion at rest)
    g = np.linspace(0, 12 * vth, 200001)
    fg = np.sqrt(2 / np.pi) * g ** 2 / vth ** 3 * np.exp(-g ** 2 / (2 * vth ** 2))
    P = getattr(np, 'trapezoid', getattr(np, 'trapz', None))(fg * -np.expm1(-n_g * sig * g * dt), g)
    for geom in GEOMS:
        m = box(geom)
        m["simulation"].update(mcc_gas="custom", mcc_gas_dir=gas, mcc_pressure=str(p_pa), mcc_pressure_unit="Pa",
                               mcc_ion_species="ions", mcc_ion_isotropic=False, dt=str(dt), n_steps="1")
        m["species"] = [{"name": "ions", "preset": "Ar+"}]
        m["loaders"] = [loader("ions", 1e-2, 1e6, 125000 if geom == "1D-Z" else 16000)]
        sim = make_sim(m)
        N = sim.sp_by_name["ions"].n
        sim.step()
        ev = sim.mcc.summary()["macro_events"]["ion_backscatter"]
        sd = np.sqrt(N * P * (1 - P)) / N
        check("M4", title, f"{geom}: collisions / ion in one step ({ev} of {N})", ev / N, P,
              tol_rel=max(0.02, 4 * sd / P))
    shutil.rmtree(gas, ignore_errors=True)


def m5_ion_thermalization():
    title = "Ar+ thermalization in Ar (Phelps tables): <K> -> 3/2 k T"
    ref = 1.5 * KB * 300.0 / QE
    curves = {}
    for geom in GEOMS:
        m = box(geom)
        m["simulation"].update(mcc_gas="Ar", mcc_pressure="1", mcc_pressure_unit="Torr", mcc_ion_species="Ar+",
                               dt="2e-9", n_steps="1500")
        m["species"] = [{"name": "Ar+", "preset": "Ar+"}]
        v0 = np.sqrt(2 * 1.0 * QE / M_AR)
        m["loaders"] = [loader("Ar+", 1e-2, 1e6, 2000 if geom == "1D-Z" else 30, drift=(str(v0), "0", "0"))]
        sim = make_sim(m)
        sp = sim.sp_by_name["Ar+"]
        t, K = [], []
        for k in range(1500):
            if k % 10 == 0:
                t.append(sim.t)
                K.append(kinetic(sp) / sp.w.sum() / QE)
            sim.step()
        t.append(sim.t)
        K.append(kinetic(sp) / sp.w.sum() / QE)
        curves[geom] = (np.array(t), np.array(K))
        Kf = float(np.mean(K[-30:]))
        check("M5", title, f"{geom}: final <K> (eV)", Kf, ref, tol_rel=0.03)
        if sim.mcc.summary()["ion_bound_exceeded"]:
            check("M5", title, f"{geom}: null-collision bound exceeded", 1, 0, tol_abs=0)
    extra["thermalization"] = {g: [c[0].tolist(), c[1].tolist()] for g, c in curves.items()}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for (geom, (t, K)), col in zip(curves.items(), ("#2a6fd6", "#e34948", "#1f9d55")):
        ax.plot(t * 1e6, K, color=col, lw=1.6, label=geom)
    ax.axhline(ref, color="0.3", ls="--", lw=1.0, label="3/2 k T (300 K)")
    ax.set_yscale("log")
    ax.set_xlabel("t (µs)")
    ax.set_ylabel("mean Ar+ kinetic energy (eV)")
    ax.set_title("Ar+ in 1 Torr Ar: charge exchange + isotropic scattering")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "M5_ion_thermalization.png"), dpi=150)
    plt.close(fig)


def m6_no_collisions_identical():
    title = "electrostatic_mcc without colliding species == electrostatic"
    for geom in GEOMS:
        hs = []
        for solver in ("electrostatic", "electrostatic_mcc"):
            m = box(geom)
            m["simulation"].update(solver=solver, dt="1e-11", n_steps="50", mcc_electron_species="")
            m["boundaries"]["z_max"].update(voltage="100")
            m["species"] = [{"name": "electrons", "preset": "electron"}]
            m["loaders"] = [loader("electrons", 1e-2, 1e12, 200 if geom == "1D-Z" else 4, temperature="2")]
            sim = make_sim(m)
            for _ in range(50):
                sim.step()
            sp = sim.sp_by_name["electrons"]
            hs.append(np.concatenate([sp.z, sp.y, sp.u0, sp.u1, sp.u2, sim.phi.ravel()]))
        check("M6", title, f"{geom}: max |difference| of particles and phi", float(np.max(np.abs(hs[0] - hs[1]))),
              0.0, tol_abs=0.0)


def _diode_model(t_end, j_scale=1.0):
    """The argon crossed-field diode of pic1d.py: 100 mTorr, d = 1 mm, V = 100 V, B = 1.2 B_H,
    flux 1e21 m^-2 s^-1 (times j_scale), 0.1 eV half-Maxwellian emission, 200 cells, dt = 2 ps."""
    m = new_model("1D-Z", "electrostatic_mcc", "crossed-field Ar diode")
    m["parameters"] = {"V0": "100", "d": "1e-3", "BH": "sqrt(2*me*e*V0)/(e*d)"}
    m["domain"].update(z_min="0", z_max="d", nz="200")
    m["boundaries"]["z_min"].update(field="conductor", voltage="0", name="cathode")
    m["boundaries"]["z_max"].update(field="conductor", voltage="V0", name="anode")
    m["objects"] = [{"name": "gap", "shape": "rectangle", "material": "vacuum", "z0": "0", "z1": "d",
                     "y0": "0", "y1": "1"}]
    m["species"] = [{"name": "electrons", "preset": "electron"}, {"name": "Ar+", "preset": "Ar+"}]
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0",
                      "current_density": f"{j_scale}*1e21*e", "energy": "0", "temperature": "0.1",
                      "velocity_distribution": "maxwellian", "particles_per_cell": "20"}]
    m["external_fields"] = [{"name": "B", "type": "uniform", "B": ["0", "0", "1.2*BH"]}]
    m["simulation"].update(mcc_gas="Ar", mcc_pressure="100", mcc_pressure_unit="mTorr",
                           mcc_electron_species="electrons", mcc_ion_species="Ar+", relativistic=False,
                           dt="2e-12", t_end=str(t_end))
    m["diagnostics"].update(history_every="50", field_every="1000000000", particle_every="1000000000",
                            live_every="1000000")
    return m


def _run_diode(t_end, j_scale):
    wd = tempfile.mkdtemp(prefix="vexpace_m7_")
    t0 = time.time()
    sim = Simulation(_diode_model(t_end, j_scale), out_dir=wd, log=lambda s: None)
    sim.run()
    wall = time.time() - t0
    s = sim.mcc.summary()
    H, cols = sim.history_array()
    shutil.rmtree(wd, ignore_errors=True)
    t = H[:, cols.index("t")]
    ia = H[:, cols.index("I_anode")]
    ie = H[:, [i for i, c in enumerate(cols) if c.startswith("Iemit")][0]]
    # history rows hold interval-averaged currents: integrate them for the emitted charge
    emitted = float(np.sum(np.abs(ie[1:]) * np.diff(t))) / QE
    win = t >= 0.5 * t[-1]
    return dict(s=s, emitted=emitted, anode=abs(np.mean(ia[win]) / np.mean(ie[win])),
                anode_all=float(np.sum(np.abs(ia[1:]) * np.diff(t))) / QE / emitted, wall=wall)


def m7_pic1d_crosscheck():
    """VEXPACE vs pic1d.py on the same crossed-field argon diode.

    M7a: test particles (vacuum field; VEXPACE runs at 1e-6 of the current so space charge is
    negligible): collisions per emitted electron and the fraction collected by the anode, a direct
    code-to-code check of the push + MCC.  M7b: the self-consistent diode (space charge of electrons and
    ions): time-averaged anode current in the second half of the run.
    """
    cache = os.path.join(OUT, "m7_pic1d_crosscheck.json")
    tp_path, sc_path = os.environ.get("PIC1D_TP_RESULT", ""), os.environ.get("PIC1D_RESULT", "")
    if not (os.path.isfile(tp_path) or os.path.isfile(sc_path)):
        if os.path.isfile(cache):   # earlier run (each comparison takes 10-45 minutes)
            c = json.load(open(cache))
            rows.extend(c["rows"])
            extra["pic1d"] = c["extra"]
            print("M7: using the stored result", cache)
        else:
            print("M7 skipped: set PIC1D_TP_RESULT / PIC1D_RESULT to the pic1d.py reference JSON files")
        return
    n0 = len(rows)
    ex = {}
    if os.path.isfile(tp_path):
        ref = json.load(open(tp_path))
        r = _run_diode(float(ref.get("t_end", 1e-7)), 1e-6)
        s, em, ninj, cnt = r["s"], r["emitted"], ref["ninj"], ref["cnt"]
        title = "Crossed-field Ar diode, test particles: VEXPACE vs pic1d.py (independent 1D code)"
        vals = {
            "elastic collisions / emitted electron": (s["real_events"]["elastic"] / em, cnt[6] / ninj),
            "excitations / emitted electron": (s["real_events"]["excitation"] / em, cnt[7] / ninj),
            "ionizations / emitted electron": (s["real_events"]["ionization"] / em, cnt[8] / ninj),
            "electrons collected by the anode / emitted": (r["anode_all"], (cnt[0] + cnt[1] + cnt[2]) / ninj),
        }
        for case, (v, rf) in vals.items():
            check("M7a", title, case, v, rf, tol_rel=0.05)
        ex["test_particle"] = dict(vexpace={k: v[0] for k, v in vals.items()},
                                   pic1d={k: v[1] for k, v in vals.items()}, wall=r["wall"])
    if os.path.isfile(sc_path):
        ref = json.load(open(sc_path))
        r = _run_diode(float(ref.get("t_end", 3e-7)), 1.0)
        s, em, ninj, cnt = r["s"], r["emitted"], ref["ninj"], ref["cnt"]
        title = "Crossed-field Ar diode, self-consistent: VEXPACE vs pic1d.py"
        check("M7b", title, "anode current / emitted current, t > t_end/2", r["anode"],
              ref["eta_p"] + ref["eta_s"], tol_rel=0.10)
        ex["self_consistent"] = dict(
            anode=[r["anode"], ref["eta_p"] + ref["eta_s"]],
            per_emitted_whole_run={"elastic": [s["real_events"]["elastic"] / em, cnt[6] / ninj],
                                   "excitation": [s["real_events"]["excitation"] / em, cnt[7] / ninj],
                                   "ionization": [s["real_events"]["ionization"] / em, cnt[8] / ninj]},
            wall=r["wall"])
    extra["pic1d"] = ex
    with open(cache, "w") as f:
        json.dump(dict(rows=rows[n0:], extra=ex), f, indent=1)


def m8_ccp_turner():
    """Reads the result of bench_mcc_ccp.py (full Turner et al. 2013 case 1, about an hour)."""
    p = os.path.join(OUT, "ccp_turner_case1.json")
    if not os.path.isfile(p):
        print("M8 skipped: run benchmarks/bench_mcc_ccp.py first")
        return
    r = json.load(open(p))
    title = "1D He CCP, Turner et al. (2013) case 1: time-averaged ion density"
    check("M8", title, f"RMS relative difference of n_i(z), interior nodes ({r['cycles']} cycles)",
          r["rms_rel_err"], 0.0, tol_abs=0.05)
    check("M8", title, "peak ion density / benchmark peak", r["peak_ratio"], 1.0, tol_rel=0.05)
    extra["ccp"] = {k: r[k] for k in ("rms_rel_err", "max_rel_err", "peak_ratio", "wall_s")}


def report():
    n_ok = sum(r["passed"] for r in rows)
    lines = ["# VEXPACE PIC-MCC benchmark report", "",
             "Generated by `benchmarks/bench_mcc.py` (solver `electrostatic_mcc`).", "",
             f"**{n_ok} / {len(rows)} checks passed.**", "",
             "| # | Benchmark | Case | VEXPACE | Reference | Error | Status |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['title']} | {r['case']} | {r['value']:.5g} | {r['reference']:.5g} | "
                     f"{r['error']} | {'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", "M1-M6 run in 1D-Z, 2D-ZY and 2D-RZ. M7 compares with `pic1d.py`, an independent 1D3V PIC-MCC "
              "code with the same collision rules (finite-difference Poisson, ion sub-cycling), for the "
              "argon crossed-field diode of `examples/crossed_field_gas_diode_mcc_1d.pic.json`. M7a: test "
              "particles in the vacuum field over 100 ns (pic1d.py seed-to-seed scatter is 0.3 %, so the "
              "+2-3 % offset is a small systematic difference, e.g. in emission sampling). M7b: the "
              "self-consistent diode over 300 ns, steady anode current. Reference numbers: "
              "`pic1d_reference_test_particle.json`, `pic1d_reference.json`. M8 is the standard 1D capacitively coupled "
              "helium discharge of Turner et al., Phys. Plasmas 20, 013507 (2013), case 1, run in full by "
              "`bench_mcc_ccp.py` (1280 RF cycles, 128 cells, 512 particles per cell).", ""]
    if os.path.isfile(os.path.join(OUT, "ccp_turner_case1.png")):
        lines += ["![Turner CCP case 1](ccp_turner_case1.png)", ""]
    lines += ["![Ar+ thermalization](M5_ion_thermalization.png)", ""]
    with open(os.path.join(OUT, "MCC_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "mcc_results.json"), "w") as f:
        json.dump(dict(rows=rows, extra=extra), f, indent=1)
    print(f"{n_ok} / {len(rows)} passed; report in {OUT}")
    return n_ok == len(rows)


if __name__ == "__main__":
    only = sys.argv[1:]
    for fn in (m1_m2_electron_rate_and_recoil, m3_energy_bookkeeping, m4_ion_rate, m5_ion_thermalization,
               m6_no_collisions_identical, m7_pic1d_crosscheck, m8_ccp_turner):
        if not only or fn.__name__.split("_")[0] in only:
            fn()
    sys.exit(0 if report() else 1)
