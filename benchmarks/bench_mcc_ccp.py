"""1D capacitively coupled helium discharge: Turner et al. (2013) PIC-MCC benchmark, case 1.

    python benchmarks/bench_mcc_ccp.py            # full case 1: 1280 RF cycles (about an hour)
    python benchmarks/bench_mcc_ccp.py --cycles 64 --check   # short smoke run, no reference check

Case 1 (M. M. Turner et al., Phys. Plasmas 20, 013507 (2013)): helium, 6.7 cm gap, 450 V at 13.56 MHz on
one electrode, gas density 9.64e20 m^-3 (about 30 mTorr) at 300 K, initial plasma 2.56e14 m^-3
(electrons 30 000 K, ions 300 K), 128 cells, 512 particles per cell, dt = 1/(400 f), 1280 cycles; the
ion density is averaged over the last 32 cycles. Cross sections: Biagi MAGBOLTZ 7.1 for electrons,
Phelps for He+ / He (isotropic and backscatter), as in the benchmark; the reference profile is the
benchmark data as tabulated in WarpX (Examples/Physics_applications/capacitive_discharge/analysis_1d.py).

Writes benchmarks/results/mcc/ccp_turner_case1.json and ccp_turner_case1.png.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from common import RESULTS, Simulation, new_model, plt

OUT = os.path.join(RESULTS, "mcc")
os.makedirs(OUT, exist_ok=True)

# Turner et al. (2013) case 1, time-averaged ion density (m^-3) on the 129 nodes of the 6.7 cm gap
REF = np.array([
    3.615140e+13, 3.649310e+13, 3.700160e+13, 3.750370e+13, 3.803490e+13, 3.858030e+13, 3.914140e+13,
    3.971730e+13, 4.033450e+13, 4.094000e+13, 4.156350e+13, 4.220910e+13, 4.287840e+13, 4.357200e+13,
    4.429100e+13, 4.503520e+13, 4.578170e+13, 4.656380e+13, 4.737210e+13, 4.819220e+13, 4.905750e+13,
    4.993360e+13, 5.085470e+13, 5.179680e+13, 5.277570e+13, 5.379100e+13, 5.486320e+13, 5.595360e+13,
    5.710280e+13, 5.829460e+13, 5.952200e+13, 6.082260e+13, 6.220160e+13, 6.368110e+13, 6.520280e+13,
    6.680680e+13, 6.853560e+13, 7.039070e+13, 7.234350e+13, 7.443040e+13, 7.664670e+13, 7.901410e+13,
    8.159660e+13, 8.436080e+13, 8.731620e+13, 9.051020e+13, 9.386320e+13, 9.742330e+13, 1.010890e+14,
    1.048750e+14, 1.087980e+14, 1.127630e+14, 1.165890e+14, 1.202870e+14, 1.238340e+14, 1.271580e+14,
    1.300660e+14, 1.326790e+14, 1.348810e+14, 1.366620e+14, 1.382180e+14, 1.393130e+14, 1.399380e+14,
    1.404460e+14, 1.404550e+14, 1.404750e+14, 1.400490e+14, 1.392120e+14, 1.381080e+14, 1.367480e+14,
    1.349150e+14, 1.326120e+14, 1.300270e+14, 1.271080e+14, 1.238330e+14, 1.202510e+14, 1.165870e+14,
    1.127130e+14, 1.087740e+14, 1.049080e+14, 1.010750e+14, 9.741190e+13, 9.389870e+13, 9.056250e+13,
    8.741220e+13, 8.444080e+13, 8.169930e+13, 7.911350e+13, 7.669090e+13, 7.445670e+13, 7.240210e+13,
    7.042020e+13, 6.857700e+13, 6.684000e+13, 6.523480e+13, 6.370320e+13, 6.226310e+13, 6.089210e+13,
    5.959620e+13, 5.833490e+13, 5.713550e+13, 5.599560e+13, 5.488050e+13, 5.383350e+13, 5.281440e+13,
    5.182910e+13, 5.087840e+13, 4.996970e+13, 4.907640e+13, 4.821260e+13, 4.738490e+13, 4.659190e+13,
    4.581770e+13, 4.505920e+13, 4.431460e+13, 4.359860e+13, 4.290670e+13, 4.222390e+13, 4.157240e+13,
    4.093110e+13, 4.031290e+13, 3.973250e+13, 3.915630e+13, 3.860640e+13, 3.805990e+13, 3.752300e+13,
    3.701210e+13, 3.651580e+13, 3.618610e+13])

GAP, FREQ, V_RF, N_GAS, T_GAS = 0.067, 13.56e6, 450.0, 9.64e20, 300.0
M_ION, N0, T_E = 6.67e-27, 2.56e14, 30000.0
KB, QE = 1.380649e-23, 1.602176634e-19


def model(nz=128, ppc=512, steps_per_cycle=400, cycles=1280):
    m = new_model("1D-Z", "electrostatic_mcc", "Turner 2013 CCP benchmark, case 1 (He)")
    m["parameters"] = {"f": str(FREQ), "Vrf": str(V_RF), "L": str(GAP)}
    m["domain"].update(z_min="0", z_max="L", nz=str(nz))
    m["boundaries"]["z_min"].update(field="conductor", voltage="0", particles="absorb", name="grounded")
    m["boundaries"]["z_max"].update(field="conductor", voltage="Vrf*sin(2*pi*f*t)", particles="absorb",
                                    name="powered")
    m["objects"] = [{"name": "gas", "shape": "rectangle", "material": "vacuum", "z0": "0", "z1": "L",
                     "y0": "0", "y1": "1"}]
    m["species"] = [{"name": "electrons", "preset": "electron"},
                    {"name": "He+", "preset": "custom", "charge": "1", "mass": str(M_ION)}]
    m["loaders"] = [
        dict(name="electrons", species="electrons", z0="0", z1="L", y0="0", y1="1", density=str(N0), ppc=str(ppc),
             temperature=str(KB * T_E / QE)),
        dict(name="ions", species="He+", z0="0", z1="L", y0="0", y1="1", density=str(N0), ppc=str(ppc),
             temperature=str(KB * T_GAS / QE))]
    m["simulation"].update(
        relativistic=False, dt=f"1/({steps_per_cycle}*f)", n_steps=str(steps_per_cycle * cycles), seed=2013,
        mcc_gas="He", mcc_pressure=str(N_GAS * KB * T_GAS), mcc_pressure_unit="Pa", mcc_temperature=str(T_GAS),
        mcc_electron_species="electrons", mcc_ion_species="He+", max_particles="1e8")
    m["diagnostics"].update(history_every="400", field_every="1000000000", particle_every="1000000000",
                            live_every="1000000000")
    return m


def node_density(sp, nz, dz):
    x = sp.z / dz
    j = np.minimum(x.astype(np.int64), nz - 1)
    f = x - j
    n = np.bincount(j, sp.w * (1 - f), minlength=nz + 1) + np.bincount(j + 1, sp.w * f, minlength=nz + 1)
    n = n / dz
    n[[0, -1]] *= 2.0   # half cells at the walls
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=1280)
    ap.add_argument("--avg-cycles", type=int, default=32)
    ap.add_argument("--check", action="store_true", help="short run: write nothing to results")
    a = ap.parse_args()
    nz, spc = 128, 400
    m = model(cycles=a.cycles)
    t0 = time.time()
    sim = Simulation(m, out_dir=None, write_output=False, log=print)
    ion = sim.sp_by_name["He+"]
    ele = sim.sp_by_name["electrons"]
    dz = GAP / nz
    n_init = node_density(ion, nz, dz)
    print(f"initial ion density (mean interior) {n_init[1:-1].mean():.4g} m^-3, {ion.n} ions, {ele.n} electrons")
    nsteps = spc * a.cycles
    avg_start = nsteps - spc * a.avg_cycles
    acc = np.zeros(nz + 1)
    nacc = 0
    hist = []
    for k in range(nsteps):
        sim.step()
        if k >= avg_start:
            acc += node_density(ion, nz, dz)
            nacc += 1
        if (k + 1) % (spc * 16) == 0:
            c = (k + 1) // spc
            hist.append([c, ion.n, ele.n, float(node_density(ion, nz, dz)[nz // 2])])
            print(f"cycle {c:5d}: ions {ion.n}, electrons {ele.n}, n_i(centre) {hist[-1][3]:.4g} m^-3, "
                  f"{time.time() - t0:.0f} s", flush=True)
    n_avg = acc / max(nacc, 1)
    wall = time.time() - t0
    z = np.linspace(0, GAP, nz + 1)
    rel = np.abs(n_avg[1:-1] - REF[1:-1]) / REF[1:-1]
    rms = float(np.sqrt(np.mean(rel ** 2)))
    peak = float(n_avg[1:-1].max() / REF.max())
    s = sim.mcc.summary()
    print(f"RMS relative error {100 * rms:.2f} %, max {100 * rel.max():.2f} %, peak ratio {peak:.4f}, {wall:.0f} s")
    if a.check:
        return
    res = dict(case="Turner et al. 2013, case 1 (He, 30 mTorr, 450 V, 13.56 MHz)", cycles=a.cycles,
               avg_cycles=a.avg_cycles, nz=nz, ppc=512, steps_per_cycle=spc, z=z.tolist(),
               n_ion_vexpace=n_avg.tolist(), n_ion_turner=REF.tolist(), rms_rel_err=rms,
               max_rel_err=float(rel.max()), peak_ratio=peak, wall_s=wall, history=hist, mcc=s)
    with open(os.path.join(OUT, "ccp_turner_case1.json"), "w") as f:
        json.dump(res, f, indent=1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(z * 100, REF / 1e14, color="0.15", lw=2.0, label="Turner et al. (2013), benchmark")
    ax.plot(z * 100, n_avg / 1e14, color="#e34948", lw=1.4, ls="--", label="VEXPACE electrostatic_mcc")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("ion density (10$^{14}$ m$^{-3}$)")
    ax.set_title(f"He CCP, case 1: ion density averaged over the last {a.avg_cycles} cycles\n"
                 f"RMS difference {100 * rms:.1f} %")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ccp_turner_case1.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
