# Unreleased

- New field solver `electrostatic_mcc` (Study / Solver): the electrostatic PIC solver plus Monte Carlo
  collisions with a neutral background gas in 1D-Z, 2D-ZY and 2D-RZ. Electron elastic, excitation (every
  channel) and ionization; ion isotropic and charge-exchange scattering; null-collision selection with
  exact thinning. Built-in Ar, He, Ne and N2 cross sections, or your own tables. See `docs/MCC.md`.
- Five examples (gas-filled diodes in 1D / ZY / RZ, a crossed-field gas diode, the Turner He CCP) and `benchmarks/bench_mcc.py`, `bench_mcc_ccp.py` (report in `benchmarks/results/mcc/`).
- Runs with `electrostatic` and `electromagnetic` are unchanged (bit-for-bit).

# VEXPACE 1.3.0

First public release, published under the earlier name VEL-PIC; the code is now VEXPACE (Virtual Experiments in
Plasma and Computational Electrodynamics).

- Geometries 1D-Z, 2D-ZY and 2D-RZ; finite-element electrostatic solver (scikit-fem) and Yee FDTD
  electromagnetic solver.
- Space-charge-limited, Fowler–Nordheim, thermionic, photo- and beam emission; Boris, Vay and Higuera–Cary
  pushers; uniform, coil, solenoid and analytic applied fields; lasers, plane waves and TEM ports.
- Model-builder graphical interface with live monitor and results viewer; command-line runner, parametric
  sweeps, MPI particle decomposition and a Python API.
- 33 ready-to-run examples, including diodes below and above the limiting current, a planar vane magnetron
  and the A6 relativistic magnetron.
- Validation suite of 107 checks against analytic theory, published results and WarpX.

License: BSD 3-Clause. Citation: see `CITATION.cff` or the "How to cite" section of the README.
