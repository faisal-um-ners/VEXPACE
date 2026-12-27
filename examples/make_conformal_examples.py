"""Generate the example projects with conformal walls.

    python examples/make_conformal_examples.py

The diodes are the models of benchmarks/bench_conformal.py; the beam on a rod is the case that
benchmarks/warpx_conformal compares with WarpX.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [HERE, ROOT, os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "benchmarks", "warpx_conformal")]

import bench_conformal as B  # noqa: E402
import setup as S  # noqa: E402
from make_see_examples import out  # noqa: E402

EVERY = dict(history_every=1, field_every=50, particle_every=50, live_every=10)


def main():
    out(B.diode_model("2D-ZY", 48), "conformal_round_diode_zy.pic.json",
        "Conformal walls: cylindrical diode with a round cathode (space-charge limited)",
        "A round cathode (radius 1 mm, 0 V) inside a round anode (2.5 mm, 20 kV), both cut along the true "
        "circle. The space-charge-limited current of the relativistic cylindrical diode is 40.1 kA per metre "
        "of length; this mesh (13 cells across the gap) gives about 11 % more, and about "
        "0.4 % more with Coarse-mesh current correction on (Emission).", every=EVERY)
    out(B.diode_model("2D-RZ", 48), "conformal_spherical_diode_rz.pic.json",
        "Conformal walls: spherical diode in RZ (space-charge limited)",
        "A spherical cathode (radius 1 mm, 0 V) inside a spherical anode (2.5 mm, 20 kV) in 2D-RZ. The "
        "space-charge-limited current of the full sphere is 162 A; this mesh (13 cells across the gap) gives about "
        "12 % more, and about 0.2 % more with Coarse-mesh current correction on (Emission).", every=EVERY)

    m = B.base(80, S.BOX / 2)
    m["domain"].update(z_min="0", z_max="4e-3", y_min="0", y_max="4e-3")
    m["simulation"].update(t_end=str(S.BEAM_TIME), cfl=str(S.CFL))
    m["objects"] = [dict(name="rod", shape="circle", material="conductor", zc=str(S.CYL[0]), yc=str(S.CYL[1]),
                         radius=str(S.CYL[2]), record_current=True)]
    z0, z1, y0, y1 = S.SLAB
    m["loaders"] = [dict(name="slab", species="electrons", z0=str(z0), z1=str(z1), y0=str(y0), y1=str(y1),
                         density=str(S.DENSITY), ppc="16", drift=[f"{S.UZ:.9g}", "0", "0"], temperature="0")]
    out(m, "conformal_beam_on_rod_zy.pic.json", "Conformal walls: electron slab onto a round rod",
        "An electron slab with u = 0.3 c hits a grounded round rod in a grounded box. About 55 % of the electrons "
        "are collected after 24 ps, the same as in WarpX with its embedded boundary "
        "(benchmarks/warpx_conformal).", every=EVERY)

    m = B.base(80, S.BOX / 2)
    m["domain"].update(z_min="0", z_max="4e-3", y_min="0", y_max="4e-3")
    m["simulation"].update(t_end="6e-11")
    m["objects"] = [dict(name="rod", shape="circle", material="dielectric", eps_r="4", zc="2.4e-3", yc="2e-3",
                         radius="0.8e-3", record_current=True)]
    m["emitters"] = [dict(name="gun", species="electrons", model="beam", z0="0", y0="1.4e-3", z1="0", y1="2.6e-3",
                          normal="+z", current_density="2e6", energy="2e4", particles_per_cell="4")]
    out(m, "conformal_dielectric_charging_zy.pic.json", "Conformal walls: a beam charges a dielectric rod",
        "A 20 keV electron beam hits a round dielectric rod (eps_r = 4). The electrons stop on the true circle "
        "and their charge stays there, so its field pushes the later electrons aside.", every=EVERY)


if __name__ == "__main__":
    main()
