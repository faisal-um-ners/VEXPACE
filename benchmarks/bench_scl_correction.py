"""Space-charge-limited current on coarse meshes, without and with the near-cathode correction (docs/THEORY.md,
section 4): planar, relativistic, coaxial and magnetized diodes, and conformal walls between grid lines."""
from __future__ import annotations

import numpy as np

from bench_conformal import scl_current
from bench_es import _relativistic_cl
from common import C, new_model, plt, quiet_diag, record, row, run, tail_mean

EM, ES = "electromagnetic", "electrostatic"


def speed(V):
    return C.c * np.sqrt(1 - 1 / (1 + V * C.e / (C.me * C.c ** 2)) ** 2)


def planar(solver, n, on, V=1e4, d=1e-3, B=0.0, gathering="auto"):
    """1D diode; ``B`` in units of the Hull cutoff field.  Returns J / J(relativistic Child-Langmuir)."""
    m = new_model("1D-Z", solver)
    m["domain"].update(z_min="0", z_max=str(d), nz=str(n))
    m["boundaries"]["z_min"].update(field="conductor", voltage="0")
    m["boundaries"]["z_max"].update(field="conductor", voltage=str(V))
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["emitters"] = [{"name": "k", "species": "e", "model": "scl", "z0": "0", "particles_per_cell": "10",
                      "near_cathode_correction": on}]
    if B:
        gam = 1 + C.e * V / (C.me * C.c ** 2)
        hull = C.me * C.c / (C.e * d) * np.sqrt(gam ** 2 - 1)
        m["external_fields"] = [{"name": "B", "type": "uniform", "B": ["0", "0", str(float(B * hull))]}]
    m["simulation"].update(t_end=str(float((30 if B else 14) * d / speed(V))), field_gathering=gathering)
    quiet_diag(m, 1)
    return -tail_mean(run(m, "scl_corr"), "I_z_max", 0.5) / _relativistic_cl(V, d)


def coax(solver, n, on, V=1e3, a=1e-3, b=2.5e-3):
    """RZ coaxial diode, cathode inside.  Returns I / I(exact)."""
    L = (b - a) * 6 / n
    m = new_model("2D-RZ", solver)
    m["domain"].update(z_min="0", z_max=str(L), nz="6", y_min=str(a), y_max=str(b), ny=str(n))
    for s in ("z_min", "z_max"):
        m["boundaries"][s].update(field="periodic", particles="periodic")
    m["boundaries"]["y_min"].update(field="conductor", voltage="0")
    m["boundaries"]["y_max"].update(field="conductor", voltage=str(V))
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["emitters"] = [{"name": "k", "species": "e", "model": "scl", "z0": "0", "y0": str(a), "z1": str(L), "y1": str(a),
                      "normal": "+y", "particles_per_cell": "3", "near_cathode_correction": on}]
    m["simulation"].update(t_end=str(float(10 * (b - a) / speed(V))))
    quiet_diag(m, 1)
    return -tail_mean(run(m, "scl_corr"), "I_y_max", 0.5) / L / (scl_current(b / a, V, False) / a)


def conformal(n, part, on, V=1e4, d=1e-3):
    """Planar diode between conformal walls; ``part`` of the first cell is open.  Returns J / J(theory)."""
    h = d / n
    zc = (1 - part) * h
    m = new_model("2D-ZY", EM)
    m["domain"].update(z_min=str(-4 * h), z_max=str((n + 5) * h), nz=str(n + 9), y_min="0", y_max=str(8 * h), ny="8")
    for s in ("y_min", "y_max"):
        m["boundaries"][s].update(field="periodic", particles="periodic")
    m["boundaries"]["z_min"].update(field="conductor", voltage="0")
    m["boundaries"]["z_max"].update(field="conductor", voltage=str(V))
    m["objects"] = [dict(name=name, shape="rectangle", material="conductor", z0=str(z0), z1=str(z1), y0="-1", y1="1",
                         voltage=v, record_current=True)
                    for name, z0, z1, v in (("cathode", -1.0, zc, "0"), ("anode", zc + d, 1.0, str(V)))]
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["emitters"] = [{"name": "k", "species": "e", "model": "scl", "surface": "object", "object": "cathode",
                      "particles_per_cell": "3", "near_cathode_correction": on}]
    m["simulation"].update(t_end=str(float(8 * d / speed(V))), wall_treatment="conformal",
                           em_conductors="held at their potentials")
    quiet_diag(m, 1)
    return -tail_mean(run(m, "scl_corr"), "I_anode", 0.5) / (8 * h) / _relativistic_cl(V, d)


def main():
    rows, notes = [], []
    cells = (13, 25, 50, 100)
    cases = {"EM planar, 10 kV": lambda n, on: planar(EM, n, on),
             "ES planar, 10 kV": lambda n, on: planar(ES, n, on),
             "EM coaxial (b/a = 2.5), 1 kV": lambda n, on: coax(EM, n, on),
             "ES coaxial (b/a = 2.5), 1 kV": lambda n, on: coax(ES, n, on)}
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, f) in zip(axes.flat, cases.items()):
        off, on = (np.array([f(n, o) for n in cells]) for o in (False, True))
        ax.axhline(0, color="k", lw=1, label="theory")
        ax.semilogx(cells, 100 * (off - 1), "o--", color="tab:orange", label="correction off (default)")
        ax.semilogx(cells, 100 * (on - 1), "s-", color="tab:blue", label="correction on")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(cells, [str(n) for n in cells])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
        rows += [row(f"{name}, {n} cells: I / I_theory", v, 1.0, 0.02) for n, v in zip(cells, on)]
        notes.append(f"{name}: " + ", ".join(f"{100 * (v - 1):+.1f} %" for v in off))
    for ax in axes[1]:
        ax.set_xlabel("cells across the gap")
    for ax in axes[:, 0]:
        ax.set_ylabel("current error (%)")
    axes[0, 0].legend(fontsize=8)
    rows.append(row("EM planar, 1 MV, 13 cells: J / J(relativistic CL)", planar(EM, 13, True, V=1e6), 1.0, 0.02))
    for g in (EM, ES):
        other = "momentum-conserving" if g == EM else "energy-conserving"
        rows.append(row(f"{g}, {other} gathering, 25 cells: J / J_theory", planar(g, 25, True, gathering=other), 1.0, 0.02))
    for part in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02):
        rows.append(row(f"EM planar, conformal wall, {part:g} of the first cell open, 13 cells: J / J_theory",
                        conformal(13, part, True), 1.0, 0.02))
    ref = planar(ES, 200, False, B=0.8, gathering="energy-conserving")
    rows.append(row("ES, B = 0.8 of the Hull cutoff, 25 cells: J / J(200 cells, uncorrected)",
                    planar(ES, 25, True, B=0.8, gathering="energy-conserving") / ref, 1.0, 0.03))
    rows.append(row("ES, B = 1.1 of the Hull cutoff, 25 cells: J / J_theory (cut off)",
                    planar(ES, 25, True, B=1.1, gathering="energy-conserving"), 0.0, 0.02, absolute=True))
    return record("41_scl_coarse_mesh", "Space-charge-limited current on coarse meshes with the near-cathode correction",
                  rows, fig, notes=f"Errors without the correction at {', '.join(map(str, cells))} cells. "
                  + "; ".join(notes) + ".")


if __name__ == "__main__":
    main()
