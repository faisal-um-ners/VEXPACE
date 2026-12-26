"""Generate the secondary-electron-emission example projects, one per SEE benchmark.

    python examples/make_see_examples.py

Each project is the model that the benchmark runs (benchmarks/bench_see.py and
benchmarks/bench_see_coax.py, numbers 35-40), with ordinary diagnostics so that it can be opened,
run and inspected in the GUI.  See docs/SEE.md.
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import json  # noqa: E402

import bench_see as B  # noqa: E402
import bench_see_coax as BC  # noqa: E402
from picstudio.model.model import new_model, save  # noqa: E402


def out(m, fname, name, description, every=None):
    diag = copy.deepcopy(new_model(m["simulation"]["geometry"], m["simulation"].get("solver", "electrostatic"))
                         ["diagnostics"])
    if every:
        diag.update({k: str(v) for k, v in every.items()})
    diag["output_dir"] = "output_" + fname.replace(".pic.json", "")
    m["diagnostics"] = diag
    m["name"] = name
    m["description"] = description
    save(m, os.path.join(HERE, fname))
    print("wrote", fname)


def main():
    # 35: an electron beam on a Vaughan wall (three channels)
    m = B._beam_model(300.0, 45.0, dict(see_electron="vaughan", see_emission_law="lambertian"), n=20000)
    m["simulation"]["n_steps"] = "40"
    out(m, "see_yield_beam_1d.pic.json", "SEE yield: 300 eV electrons on a Vaughan wall",
        "20 000 cold electrons of 300 eV strike a grounded wall at 45 degrees from the normal. The wall has "
        "the EDIPIC-type Vaughan model (delta_max = 2 at 300 eV): about 0.06 of them are reflected "
        "elastically, 0.15 backscattered inelastically and 1.95 true secondaries leave per incident "
        "electron (counts in the SEE history columns). See docs/SEE.md and benchmark 35.",
        every=dict(history_every=1, field_every=10, particle_every=10, live_every=5))
    # 36: ion-induced emission
    m, n = B.ion_model(500.0)
    out(m, "see_ion_induced_1d.pic.json", "SEE: ion-induced electron emission (gamma = 0.35)",
        "A cold 500 eV H+ beam strikes a grounded wall whose ion-induced yield is gamma = 0.35 above 100 eV. "
        "The wall current is the ion current times (1 + gamma); Isee_z_max in the history is the current of "
        "the emitted electrons. Set the beam energy below 100 eV and the emission stops. Benchmark 36.",
        every=dict(history_every=1, field_every=20, particle_every=20, live_every=10))
    # 37: multipactor between plates at 120 V (slow resonance) -- the 200 V case is
    # multipactor_parallel_plates_1d.pic.json
    m, n = B.mp_model(120.0, periods=12)
    out(m, "see_multipactor_120V_1d.pic.json", "SEE: two-surface multipactor at 120 V (first-order resonance)",
        "Parallel plates 1.5 mm apart, one driven at 1 GHz with V0 = 120 V, Vaughan true-secondary emission "
        "(delta_max = 2 at 300 eV) and cold emission at 2 eV. The electrons lock onto the first-order "
        "resonance with impact energy 80 eV, where delta = 1.311, and their number grows by delta^2 = 1.72 "
        "per RF period (Hatch-Williams / Vaughan theory). Benchmark 37; the 200 V case is "
        "multipactor_parallel_plates_1d.pic.json.",
        every=dict(history_every=10, field_every=500, particle_every=500, live_every=100))
    # 38: plasma sheath with an emitting wall (EDIPIC problem), gamma = 0.9 (virtual cathode)
    ref = json.load(open(os.path.join(B.REF, "edipic_see_sheath.json")))
    m, L = B.sheath_model(0.9, ref)
    out(m, "see_sheath_virtual_cathode_1d.pic.json",
        "SEE: plasma sheath with an emitting wall (gamma = 0.9, virtual cathode)",
        "A collisionless hydrogen plasma slab (n = 1e16 m^-3, Te = 20 eV, Ti = 2 eV) between a symmetry plane "
        "and a grounded wall that emits true secondaries with a constant yield gamma = 0.9 (T = 1 eV). Above "
        "the Hobbs-Wesson critical yield 0.81 the emission is space-charge limited and a potential minimum "
        "(virtual cathode) forms in front of the wall. Change see_const_true to 0, 0.5 or 0.75 for the other "
        "cases of benchmark 38, which compares this problem with the EDIPIC code.",
        every=dict(history_every=100, field_every=5000, particle_every=20000, live_every=1000))
    # 39: coaxial multipactor of Iqbal et al. 2026, Fig. 2(a) and 2(b)
    for eps, fname, title, V in ((None, "see_coax_multipactor_pec_rz.pic.json",
                                  "SEE: coaxial multipactor, PEC-PEC line (Iqbal et al. 2026, Fig. 2a)", 300.0),
                                 (4.6, "see_coax_multipactor_dielectric_rz.pic.json",
                                  "SEE: coaxial multipactor with a dielectric annulus (Iqbal et al. 2026, Fig. 2b)",
                                  300.0 * (1 + 1 / 4.6))):
        m = BC.coax_model(V, 3.0, eps)
        geo = ("a 2-3 mm vacuum annulus between PEC conductors" if eps is None else
               "a 2-3 mm vacuum annulus with an eps_r = 4.6 dielectric annulus at 3-4.5 mm (outer conductor "
               "at 4.5 mm, no surface charging)")
        out(m, fname, title,
            f"Coaxial line with {geo}, the inner conductor driven at f = 3 GHz (f d = 3 GHz mm) with "
            f"V_rms = {V:.0f} V. All surfaces have the revised Vaughan yield of Iqbal, Mashrafi & Zhang, Phys. "
            "Plasmas 33, 123508 (2026) (E_max0 = 250 eV, delta_max0 = 2.5, E_th = 19.34 eV) and weighted "
            "sampling, so the macro-particle number stays constant while the electron number (the summed "
            "weight) grows by about 2.4 per RF period. Seed electrons are launched from the inner conductor "
            "during the first period. Benchmark 39 sweeps f d and V to reproduce the paper's Fig. 2"
            + ("." if eps is None else "; the dielectric raises the voltage threshold by 1 + 1/eps_r."),
            every=dict(history_every=10, field_every=400, particle_every=400, live_every=100))
    # 40: the plates of benchmark 37 with all three emission types, compared with EDIPIC
    m, n = B.mp_edipic_model(200.0, True, 5, ppc=32)
    out(m, "see_multipactor_edipic_1d.pic.json", "SEE: two-surface multipactor at 200 V, compared with EDIPIC",
        "Parallel plates 1.5 mm apart, one driven at 1 GHz with V0 = 200 V. Both have the full EDIPIC-type "
        "yield (true secondaries with delta_max = 2 at 300 eV, elastic and inelastic backscattering) and "
        "emit true secondaries with EDIPIC's Maxwellian law at a mean energy of 2 eV. After the first period "
        "the electron number grows about 1.7 times per RF period. Benchmark 40 compares it with EDIPIC.",
        every=dict(history_every=10, field_every=500, particle_every=500, live_every=100))


if __name__ == "__main__":
    main()
