"""VEXPACE side of the WarpX comparison of two relativistic examples.

    python run_vexpace.py diode SEED OUT.npy [REFINEMENT]
    python run_vexpace.py magnetron SEED OUT.npy
"""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from picstudio.core.simulation import Simulation  # noqa: E402
from picstudio.model import model as M  # noqa: E402

QE = 1.602176634e-19


def start(example, seed, **simulation):
    m = M.load(os.path.join(ROOT, "examples", example + ".pic.json"))
    m["simulation"].update(seed=seed, **simulation)
    m["diagnostics"].update(live_every="1000000", field_every="1000000", particle_every="1000000",
                            history_every="1000000")
    return m


def run(m, sample):
    s = Simulation(m, write_output=False, log=lambda *a: None)
    print("dt", s.dt, "steps", s.n_steps)
    names, rows = s.history_columns(), []
    for i in range(s.n_steps):
        s.step()
        if (i + 1) % 20 == 0:
            rows.append(sample(s, dict(zip(names, s.history_row()))))
    return np.array(rows, float)


def diode(seed, r):
    m = start("relativistic_diode_rz_em", seed, t_end="3e-9" if r > 1 else "5e-9")
    m["domain"].update(nz=str(200 * r), ny=str(60 * r))

    def sample(s, h):
        y, g, p = s.yee, s.grid, s.species[0]
        return (s.t, -np.asarray(y.E1)[100 * r, 20 * r:].sum() * g.dy,
                -np.asarray(y.E0)[180 * r:200 * r, 0].sum() * g.dz, p.n, p.w.sum() * QE,
                abs(h["Iemit_cathode_tip"]), abs(h["I_z_max"]), abs(h["I_y_max"]), 0.0)
    return run(m, sample)


def magnetron(seed):
    # WarpX runs without field smoothing
    def sample(s, h):
        p = s.species[0]
        return (s.t, p.n, p.w.sum() * QE, abs(h["Iemit_cathode"]), 0.0, abs(h["I_y_min"]), h["probe_cav2_Ez"],
                h["probe_gap_Ey"], h["W_field"])
    return run(start("planar_magnetron_em", seed, smoothing="0"), sample)


if __name__ == "__main__":
    case, seed, out = sys.argv[1:4]
    np.save(out, diode(seed, int(sys.argv[4]) if len(sys.argv) > 4 else 1) if case == "diode" else magnetron(seed))
