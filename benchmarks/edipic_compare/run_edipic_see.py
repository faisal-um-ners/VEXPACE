"""Run EDIPIC (1D) for the VEXPACE secondary-emission benchmarks and store its results.

Needs a compiled EDIPIC 1D and an MPI launcher; the results are saved in
``benchmarks/edipic_compare/reference`` so that ``bench_see.py`` runs without EDIPIC.

    export EDIPIC_SRC=/path/to/EDIPIC          # clone of github.com/PrincetonUniversity/EDIPIC
    export EDIPIC_EXE=/path/to/edipic1d.out    # built from $EDIPIC_SRC/src (see README.md here)
    python benchmarks/edipic_compare/run_edipic_see.py [yields] [sheath] [multipactor]

yields : EDIPIC's own yield functions (elastic, inelastic, true) at 0, 45 and 70 degrees, written
         by the patched initialisation routine (see README.md, one extra output loop).
sheath : collisionless plasma slab between a specularly reflecting wall (left) and an absorbing,
         grounded, secondary-emitting wall (right), for several constant true-secondary yields.
multipactor : two parallel plates, the left one driven at V0 sin(2 pi f t), both with the Vaughan yield
         (needs the RF voltage and particle-number patches of README.md).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edipic_io as E  # noqa: E402

REF = os.path.join(HERE, "reference")
WORK = os.path.join(HERE, "work")

# Yield-model parameters shared with VEXPACE (bench_see.yields); VEXPACE's defaults
YIELD = dict(E0=12.5, Emax=300.0, dmax=2.0, ks=1.0, el_E0=2.0, el_Em=10.0, el_r=0.55, el_dE=14.0,
             el_hi=0.03, in_f=0.07)

# sheath problem
SHEATH = dict(n=1e16, Te=20.0, Ti=2.0, L=0.02, amu=1.0, ppc=200, t_ns=300.0, T_see=1.0,
              gammas=(0.0, 0.5, 0.75, 0.9), probes_mm=(1.0, 5.0, 10.0, 15.0, 18.0, 19.0),
              snaps_ns=(100.0, 200.0, 300.0), avg_steps=500,
              seeds=(123456, 234567, 345678, 456789, 567891, 678912, 789123, 891234),   # EDIPIC's example seed first
              # more runs at gamma = 0.75, where the electron flux amplifies the noise of the yield four times
              extra_seeds={"0.75": tuple(range(207919, 295029, 7919))})

# two-plate multipactor: the plates of benchmark 37 with EDIPIC's Maxwellian emission (mean energy 2 eV)
MULTIPACTOR = dict(f=1e9, d=1.5e-3, n=2.5e10, T0=1.0, T_see=2.0 / 1.5, cells=64, ppc=200, dt_ps=1.0,
                   seeds=(21, 22, 23, 24),
                   # voltage (V), all three emission types?, RF periods, time step and mesh divided by
                   cases=((120.0, False, 8, 1), (200.0, False, 5, 1), (200.0, False, 5, 4), (200.0, True, 5, 1),
                          (200.0, True, 5, 4), (80.0, True, 6, 1), (300.0, True, 6, 1)))


def _common(t_ns, extra_initial=(), seed=123456):
    s = SHEATH
    return {
        "ssc_initial.dat": [("Left wall potential is fixed", 1), ("Seed for random numbers generator", seed), ("Plasma layer width", s["L"]),
                            ("Ion mass (a.m.u.", s["amu"]), ("Ion temperature (eV)", s["Ti"]),
                            ("Plasma density (m^-3)", s["n"]), ("Electron temperature (eV)", s["Te"]),
                            ("Number of macroparticles per cell", s["ppc"]),
                            ("Duration of simulation", t_ns), *extra_initial],
        "ssc_anisotropy.dat": [("X-temperature", s["Te"]), ("Z-temperature", s["Te"]),
                               ("Maximal velocity for initial distribution", 6),
                               ("Plasma density (m^-3)", s["n"])],
        "ssc_ebeam.dat": [("1 = turned on", 0)],
    }


def _see_settings(gamma, elastic=0, inelastic=0, true_model=1, ion_model=0):
    s = SHEATH
    y = YIELD
    return [("2 = specular reflection", 2),
            ("2 = constant (Maxwellian source", 0),
            ("2 = function 1-1 of incident electron energy", elastic),
            ("1 = random", 1),
            ("Value of the coefficient (from 0 to 1)", 0.0, 1),
            ("LOWER energy boundary", 0.0, 1), ("UPPER energy boundary", 10000.0, 1),
            ("Threshold energy, [eV]", y["el_E0"], 1), ("Maximal yield energy", y["el_Em"]),
            ("Maximal yield at low energies", y["el_r"]), ("Half-width of decaying part", y["el_dE"]),
            ("Yield, high energy", y["el_hi"]),
            ("2 = function 2-1 of incident electron energy", inelastic),
            ("Value of the coefficient (from 0 to 1)", 0.0, 2),
            ("LOWER energy boundary", 0.0, 2), ("UPPER energy boundary", 10000.0, 2),
            ("Yield (fraction of total yield", y["in_f"]),
            ("2 = function 3-1 of incident electron energy", true_model),
            ("Value of the coefficient -", gamma),
            ("LOWER energy boundary", 0.0, 3), ("UPPER energy boundary", 10000.0, 3),
            ("Threshold energy, [eV]", y["E0"], 2), ("Maximal emission energy", y["Emax"]),
            ("Maximal emission coefficient", y["dmax"]), ("Smoothness factor", y["ks"]),
            ("Temperature, [eV]", s["T_see"]),
            ("2 = 100% ion adsorption", ion_model)]


def _diagnostics(steps_per_out, probes_mm, snaps_ns):
    items = [("Step for saving", steps_per_out), ("Start collecting data", 1),
             ("Average during", steps_per_out), ("Skip periods of averaging", 1000)]
    return items


def _write_probes_and_snaps(path, probes_mm, snaps_ns):
    """Replace the probe list and snapshot groups of ssc_diagnostics.dat."""
    lines = open(path).read().split("\n")
    i = next(k for k, l in enumerate(lines) if "Number of probes" in l)
    j = next(k for k, l in enumerate(lines) if "SNAPSHOTS CREATION CONTROL" in l)
    new = lines[:i + 1] + [f"     {len(probes_mm):3d}", lines[i + 2]]
    new += [f"  {-p:10.3f}" for p in probes_mm]
    rest = lines[j:]
    k = next(k for k, l in enumerate(rest) if "Number of groups of snapshots" in l)
    rest[k + 1] = f"      {len(snaps_ns):2d}"
    groups = [f"            {t - 1e-3:10.3f}            {t:10.3f}              {1:4d}" for t in snaps_ns]
    rest = rest[:k + 4] + groups + rest[k + 5:]
    open(path, "w").write("\n".join(new + rest))


def yields(src, exe):
    run_dir = os.path.join(WORK, "yields")
    st = _common(0.01)
    st["ssc_secondary.dat"] = _see_settings(0.0, elastic=2, inelastic=2, true_model=2)
    E.prepare(run_dir, src, exe, st)
    E.run(run_dir, nproc=2)
    d = np.loadtxt(os.path.join(run_dir, "dim_seecoef_vs_energy_angles.dat"))
    os.makedirs(REF, exist_ok=True)
    np.savetxt(os.path.join(REF, "edipic_see_coefficients.csv"), d, delimiter=",", fmt="%.7e",
               header="angle_deg,energy_eV,elastic,inelastic,true,total  (EDIPIC Coeff_SEE_* functions; "
                      "parameters: " + json.dumps(YIELD) + ")")
    print("EDIPIC yield table:", d.shape)


def _sheath_case(src, exe, g, seed):
    s = SHEATH
    run_dir = os.path.join(WORK, f"sheath_g{g:.2f}" + ("" if seed == s["seeds"][0] else f"_s{seed}"))
    log = os.path.join(run_dir, "out.txt")
    if os.environ.get("EDIPIC_REUSE") and os.path.exists(log) and "Job finished" in open(log).read():
        info = E.parse_log(log)            # finished earlier with the same settings
    else:
        st = _common(s["t_ns"], seed=seed)
        st["ssc_secondary.dat"] = _see_settings(g, true_model=1 if g > 0 else 0)
        st["ssc_diagnostics.dat"] = _diagnostics(s["avg_steps"], s["probes_mm"], s["snaps_ns"])
        E.prepare(run_dir, src, exe, st)
        _write_probes_and_snaps(os.path.join(run_dir, "ssc_diagnostics.dat"), s["probes_mm"], s["snaps_ns"])
        info = E.run(run_dir, nproc=int(os.environ.get("EDIPIC_NP", "2")))
    F = np.loadtxt(os.path.join(run_dir, "dim_F_vst.dat"))
    W = np.loadtxt(os.path.join(run_dir, "dim_n_rightwall_vst.dat"))
    Y = np.loadtxt(os.path.join(run_dir, "dim_gamma_right_vst.dat"))
    EE = np.loadtxt(os.path.join(run_dir, "dim_avgenergy_rightemit_vst.dat"))
    snaps = sorted(f for f in os.listdir(run_dir) if f.endswith("_all_vsx.dat"))
    prof = [E.read_snapshot(os.path.join(run_dir, f))[:, :5].tolist() for f in snaps]
    print(f"gamma = {g}, seed = {seed}: {info}", flush=True)
    return {
        "info": info,
        "t_ns": F[:, 0].tolist(), "phi_probes": F[:, 1:].tolist(),
        "wall_t_ns": W[:, 0].tolist(), "rate_e": W[:, 1].tolist(), "rate_i": W[:, 2].tolist(),
        "rate_emit": W[:, 3].tolist(),
        "yield_t_ns": Y[:, 0].tolist(), "yield_e": Y[:, 1].tolist(),
        "emit_energy_eV": EE[:, 1].tolist(),
        "profiles": prof, "profile_files": snaps,
    }


def sheath(src, exe):
    """One run per (gamma, seed); the first seed's run is kept whole (plots), the others add their
    probe and wall-flux time series under "seeds" so that bench_see compares ensemble averages."""
    from concurrent.futures import ThreadPoolExecutor
    s = SHEATH
    seeds = {g: tuple(s["seeds"]) + tuple(s["extra_seeds"].get(f"{g:.2f}", ())) for g in s["gammas"]}
    jobs = [(g, seed) for g in s["gammas"] for seed in seeds[g]]
    par = int(os.environ.get("EDIPIC_JOBS", "1"))
    with ThreadPoolExecutor(par) as ex:
        res = dict(zip(jobs, ex.map(lambda j: _sheath_case(src, exe, *j), jobs)))
    out = {"params": s, "cases": {}}
    for g in s["gammas"]:
        case = res[(g, s["seeds"][0])]
        case["seeds"] = {str(seed): {k: res[(g, seed)][k] for k in
                                     ("t_ns", "phi_probes", "wall_t_ns", "rate_e", "rate_i", "rate_emit")}
                         for seed in seeds[g]}
        out["cases"][f"{g:.2f}"] = case
    os.makedirs(REF, exist_ok=True)
    with open(os.path.join(REF, "edipic_see_sheath.json"), "w") as fh:
        json.dump(out, fh)


def _multipactor_case(src, exe, V0, full, periods, refine, seed):
    """Electron number of one run, 50 values per RF period, relative to the start.

    The space charge is negligible (n = 2.5e10 m^-3).  EDIPIC derives the mesh from the Debye length and the
    time step from the mesh and the largest expected velocity."""
    p, y = MULTIPACTOR, YIELD
    e, me, eps0 = 1.602177e-19, 9.10938e-31, 8.854188e-12
    v_t = np.sqrt(2 * p["T0"] * e / me)                               # EDIPIC's thermal velocity
    dx = p["d"] / p["cells"] / refine
    n_debye = round(v_t / np.sqrt(p["n"] * e ** 2 / (eps0 * me)) / dx)
    v_max = round(dx * refine / (p["dt_ps"] * 1e-12 * v_t))
    run_dir = os.path.join(WORK, f"multipactor_{V0:.0f}V_{'all' if full else 'true'}_dt{refine}_s{seed}")
    st = {
        "ssc_initial.dat": [("Left wall potential is fixed", 0), ("Seed for random numbers generator", seed),
                            ("Plasma layer width", p["d"] + 1e-7), ("Ion mass (a.m.u.", 90000),
                            ("Ion temperature (eV)", 0.001), ("Plasma density (m^-3)", p["n"]),
                            ("Electron temperature (eV)", p["T0"]),
                            ("Number of macroparticles per cell", p["ppc"] // refine),
                            ("Number of cells per Debye", n_debye), ("Maximal expected velocity", v_max),
                            ("Duration of simulation", periods / p["f"] * 1e9)],
        "ssc_anisotropy.dat": [("X-temperature", p["T0"]), ("Z-temperature", p["T0"]),
                               ("Maximal velocity for initial distribution", 6),
                               ("Plasma density (m^-3)", p["n"])],
        "ssc_ebeam.dat": [("1 = turned on", 0)],
        "ssc_secondary.dat": [("2 = specular reflection", 0), ("2 = constant (Maxwellian source", 0),
                              ("2 = function 1-1 of incident electron energy", 2 if full else 0),
                              ("1 = random", 1),
                              ("Threshold energy, [eV]", y["el_E0"], 1), ("Maximal yield energy", y["el_Em"]),
                              ("Maximal yield at low energies", y["el_r"]),
                              ("Half-width of decaying part", y["el_dE"]),
                              ("Yield, high energy", y["el_hi"] if full else 0.0),
                              ("2 = function 2-1 of incident electron energy", 2 if full else 0),
                              ("Yield (fraction of total yield", y["in_f"] if full else 0.0),
                              ("2 = function 3-1 of incident electron energy", 2),
                              ("Threshold energy, [eV]", y["E0"], 2), ("Maximal emission energy", y["Emax"]),
                              ("Maximal emission coefficient", y["dmax"]), ("Smoothness factor", y["ks"]),
                              ("Temperature, [eV]", p["T_see"]), ("2 = 100% ion adsorption", 1)],
        "ssc_diagnostics.dat": _diagnostics(20 * refine, [], []),
    }
    E.prepare(run_dir, src, exe, st)
    with open(os.path.join(run_dir, "rf.dat"), "w") as fh:
        fh.write(f"{V0} {p['f']}\n")
    number = os.path.join(run_dir, "npart.dat")
    if os.path.exists(number):
        os.remove(number)
    info = E.run(run_dir, nproc=2)
    a = np.loadtxt(number)
    t = np.arange(50 * periods + 1) / 50.0
    n0 = p["ppc"] // refine * p["cells"] * refine
    N = np.interp(t, np.r_[0.0, a[:, 0] * p["f"] * 1e-9], np.r_[n0, a[:, 1]]) / n0
    print(f"multipactor {V0:.0f} V, all types = {full}, dt / {refine}, seed {seed}: N/N0 = {N[-1]:.4g}, {info}",
          flush=True)
    return N


def multipactor(src, exe):
    from concurrent.futures import ThreadPoolExecutor
    p = MULTIPACTOR
    jobs = [(*c, seed) for c in p["cases"] for seed in p["seeds"]]
    with ThreadPoolExecutor(int(os.environ.get("EDIPIC_JOBS", "1"))) as ex:
        res = dict(zip(jobs, ex.map(lambda j: _multipactor_case(src, exe, *j), jobs)))
    out = {"params": p, "cases": [dict(V0=c[0], all_types=c[1], periods=c[2], refine=c[3],
                                       N=[np.round(res[(*c, seed)], 6).tolist() for seed in p["seeds"]])
                                  for c in p["cases"]]}
    with open(os.path.join(REF, "edipic_see_multipactor.json"), "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    src, exe = os.environ["EDIPIC_SRC"], os.environ["EDIPIC_EXE"]
    todo = sys.argv[1:] or ["yields", "sheath"]
    if "yields" in todo:
        yields(src, exe)
    if "sheath" in todo:
        sheath(src, exe)
    if "multipactor" in todo:
        multipactor(src, exe)
