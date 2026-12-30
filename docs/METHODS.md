# What VEXPACE can do: list of methods

Every method in VEXPACE, where it is in the code, and what differs from WarpX and EDIPIC. Read this first if you want to
use, check or extend the code. Equations are in [Numerical methods](THEORY.md); test results are in the
[validation report](../benchmarks/results/VALIDATION_REPORT.md). File paths below are inside `picstudio/`.

**In one paragraph.** VEXPACE is a particle-in-cell code for vacuum electronics, beams, diodes and low-temperature
plasmas in 1D (z), 2D Cartesian (z, y) and 2D axisymmetric (z, r), always with three velocity components. It solves electrostatic
problems, with or without gas collisions, and full Maxwell problems. Its main strengths are self-consistent emission from
metal surfaces, metal walls of any shape with finite conductivity, and a graphical interface for the whole workflow.

## 1. Most important differences

The points a new user or developer should know before anything else.

1. **Sharp metal corners are corrected at conformal walls** (`fields/metal_corners.py`). The field is singular at a sharp
   edge, and a plain mesh puts resonances too low. VEXPACE uses the known static field at the edge; nothing is fitted.
   The groove mode of a reentrant grating at 10 µm is 0.04 % low, instead of 1.4 %. We found no such correction in WarpX's
   documentation or in its field solver; its error in the same test is 0.22 % (`benchmarks/warpx_spr`). See
   [Conformal walls](CONFORMAL_WALLS.md).
2. **Emission is part of the code.** Space-charge-limited, Fowler–Nordheim, thermionic with Schottky lowering, photo and
   beam emission work on domain sides and on objects of any shape (`sources/emitters.py`).
3. **Coarse-mesh correction of the space-charge-limited current** (option, off by default). It brings the current of planar and
   coaxial diodes within about 1 % of theory with 13 cells across the gap, instead of 7 to 14 % too high.
4. **Metal loss without meshing the metal.** A time-domain surface impedance gives copper-like walls their skin-effect loss,
   on stair-step and on conformal walls (`fields/surface_impedance.py`).
5. **Electrodes keep their voltage in electromagnetic runs.** Each conductor can act as an ideal voltage source, so the gap
   does not discharge as current flows (`fields/circuit.py`).
6. **The electrostatic solver is a finite-element solver** (scikit-fem), with dielectrics that charge up and a locally refined
   triangular mesh.
7. **Gauss's law on the axis is exact in RZ.** The on-axis update uses a factor 3 where WarpX uses 4 (THEORY section 5).

## 2. Fields

| Method | What it is for | Code | Source |
|---|---|---|---|
| Finite-element Poisson solver (Q1 in 2D, P1 in 1D), direct factorisation | electrostatic runs, dielectrics, several electrodes with V(t) | `fields/poisson.py` | scikit-fem |
| Separable direct Poisson solver | faster, same answer, for plain rectangular domains | `fields/fast_poisson.py` | Lynch, Rice & Thomas 1964 |
| Graded mesh along z or y | finer cells near a cathode | `mesh/grid.py`, `mesh/refine.py` | THEORY section 1 |
| Local triangular mesh (P1), electrostatic only | fine cells in a chosen region only | `mesh/local.py`, `fields/local_es.py` | [LOCAL_MESH](LOCAL_MESH.md) |
| Yee FDTD Maxwell solver, 1D, ZY and RZ (m = 0) | waves, tubes, relativistic beams | `fields/fdtd.py`, `fields/fdtd_kernels.py` | Yee 1966 |
| Graded matched-loss absorbing layer | open ends and sides | `fields/fdtd.py` | THEORY section 5 |
| Conducting, symmetry, periodic and axis boundaries | domain sides | `fields/fdtd.py`, `fields/poisson.py` | |
| Stair-step walls (default) | walls that lie on grid lines | `geometry/shapes.py` | |
| Conformal cut-cell walls, 2D electromagnetic (experimental) | curved, sloped or off-grid walls | `fields/open_conformal.py`, `fields/conformal_step.py` (fast step), `particles/open_cut_geometry.py`, `particles/cut_kernels.py` | THEORY section 5 |
| Static field on the same cut cells | electrode voltages and initial field with conformal walls | `fields/conformal_static.py` | THEORY section 5 |
| Sharp-corner correction | gratings, lips, vanes with conformal walls | `fields/metal_corners.py` | THEORY section 5 |
| Surface impedance (SIBC), 40-pole diffusive form | loss of a good conductor, ZY; conformal walls also in RZ | `fields/surface_impedance.py` | file header |
| Volume materials (σ, εr, μr), lossy loads | dielectrics, resistive loads, RF output load | `fields/fdtd.py` | |
| Calibration of a load to a wanted Q | magnetrons and cavities | `core/qcal.py` | matrix-pencil ring-down |
| Electrodes held at their voltage | driven diodes and magnetrons | `fields/circuit.py` | file header |
| Laser, plane-wave and TEM-port sources | waves entering the domain | `sources/em_sources.py` | |
| Applied B and E fields | magnets, guide fields | `fields/external.py` | |

## 3. Particles

| Method | What it is for | Code | Source |
|---|---|---|---|
| Boris, Vay and Higuera–Cary pushers | motion in E and B, relativistic or not | `particles/kernels.py` | Boris 1970; Vay 2008; Higuera & Cary 2017 |
| Linear (cloud-in-cell) shape | all deposits and gathers | `particles/kernels.py` | Birdsall & Langdon 1985 |
| Momentum- or energy-conserving gathering | choice between no self-force and less grid heating | `particles/kernels.py` | THEORY section 3 |
| Charge-conserving current (Esirkepov, closed form) | Gauss's law holds to round-off in electromagnetic runs | `particles/kernels.py` | Esirkepov 2001 |
| Work-centered implicit coupling (option, ZY electromagnetic) | field work and particle energy match exactly | `core/work_centered.py`, `particles/work_centered.py` | [WORK_CENTERED_COUPLING](WORK_CENTERED_COUPLING.md) |
| Beam self-B in electrostatic runs | relativistic beams without a Maxwell solve | `core/simulation.py` | |
| Current and field filters (1-2-1) | less particle noise | `core/simulation.py` | Birdsall & Langdon 1985 |
| Particle loading, optional quiet start | plasmas and beams at t = 0 | `sources/loaders.py`, `sources/distributions.py` | |

## 4. Emission, secondary electrons and gas

| Method | What it is for | Code | Source |
|---|---|---|---|
| Space-charge-limited emission from Gauss's law | Child–Langmuir diodes, also curved, magnetised or relativistic | `sources/emitters.py` | THEORY section 4 |
| Coarse-mesh current correction (option) | the right current with few cells across the gap | `sources/emitters.py` | THEORY section 4 |
| Fowler–Nordheim (Murphy–Good) field emission | field emitters, with local surface field | `sources/emitters.py` | Forbes' approximation |
| Thermionic emission with Schottky lowering | hot cathodes | `sources/emitters.py` | Richardson–Dushman |
| Photo and beam emission, pulse shapes | photocathodes, injected beams | `sources/emitters.py`, `sources/pulses.py` | [BEAM_PULSES](BEAM_PULSES_DISTRIBUTIONS.md) |
| Secondary electrons: elastic, inelastic, true; ion-induced | multipactor, sheaths, collectors | `particles/see.py` | Vaughan 1989, 1993; [SEE](SEE.md) |
| Monte Carlo collisions with a uniform gas (electrostatic) | gas discharges in Ar, He, Ne, N2 or your own gas data | `mcc/collisions.py`, `mcc/gases/` | [MCC](MCC.md) |

## 5. Running and analysing

| Method | What it is for | Code |
|---|---|---|
| Graphical model builder, live monitor, results and figure export | the whole workflow without writing a script | `gui/`, `post/` |
| CPU threads (Numba) | default on every platform | `particles/kernels.py` |
| NVIDIA GPU backend (option) | large particle numbers | `gpu/`, [GPU](GPU.md) |
| MPI over particles, parameter sweeps | many particles; many cases | `core/parallel.py`, `core/sweep.py` |
| Energy-conversion diagnostics, boundary power spectrum | where the beam energy goes; output power by frequency | `diagnostics/energy.py`, `diagnostics/spectral_power.py` |
| Reference solver for space-charge-limited flow from small emitters | check of the PIC result | `core/confined_flow.py` |

## 6. What differs from WarpX and EDIPIC

Checked on 2026-12-28 against [WarpX's input reference](https://warpx.readthedocs.io), the
[EDIPIC page](https://pcrf.princeton.edu/capabilities/modeling-tools-and-computer-codes/edipic-code), the
[EDIPIC](https://github.com/PrincetonUniversity/EDIPIC) and
[EDIPIC-2D](https://github.com/PrincetonUniversity/EDIPIC-2D) repositories, and the
[2025 GEC abstract](https://archive.aps.org/gec/2025/it1/1) on EDIPIC-2D. "Not listed" means that we did not find it there; it may
still be possible, for example through WarpX's Python callbacks. These codes change, so check their current documentation.

| | VEXPACE | WarpX | EDIPIC (1D and 2D) |
|---|---|---|---|
| Aimed at | vacuum electronics, beams, diodes, gas discharges | laser and beam acceleration, large plasma problems | low-temperature bounded plasmas |
| Geometry | 1D, ZY, RZ (m = 0) | 1D, 2D, 3D, RZ with several modes, 1D cylinder and sphere | 1D; 2D Cartesian and cylindrical |
| Electrostatic solver | finite elements, explicit | finite differences with multigrid, or FFT; explicit and implicit | 1D: direct implicit; 2D: explicit |
| Electromagnetic solver | Yee, full Maxwell | Yee, CKC, PSATD, conformal, hybrid; Darwin | 2D: Darwin, direct implicit (no light waves) |
| Curved metal walls | cut cells, 2D electromagnetic only | cut cells (embedded boundary) | inner objects on the grid |
| Sharp-corner correction | yes, conformal walls | not listed | not listed |
| Wall loss from surface impedance | yes | not listed | not listed |
| Space-charge-limited, field, thermionic emission laws | all three | given particle flux, also from embedded walls | thermal and beam emission |
| Secondary electrons | yes, EDIPIC-type model plus further options | not listed | yes |
| Gas collisions | Monte Carlo, electrostatic only | Monte Carlo, DSMC, Coulomb, fusion | Monte Carlo; 1D also Coulomb |
| External circuit | ideal voltage sources only | not listed | 2D: yes |
| Open boundary | graded lossy layer | PML | not listed |
| Particle shape | linear | orders 1 to 4 | not checked |
| Mesh refinement | electrostatic only | patches, electrostatic and electromagnetic | not listed |
| Parallel | CPU threads, one GPU per process, MPI over particles | MPI over the domain, GPUs, very large machines | MPI |
| Interface | graphical, or Python and JSON | input files or Python | input files |
| Language, licence | Python and Numba; own terms (`LICENSE`) | C++; BSD | Fortran; GPL-3 |

A term-by-term comparison of the algorithms with WarpX, and the measured differences between the codes, is in
[Comparison with other codes](COMPARISON.md).

**Independent code.** The methods are written from the published papers named above and in the README. No source code of WarpX or
EDIPIC is included. The Ar and He cross-section tables come from the WarpX data repository
([third-party notices](../THIRD_PARTY_NOTICES.md)).

## 7. When another code is the better choice

- 3D geometry, or fields that vary around the axis in RZ: WarpX.
- Laser–plasma acceleration at scale, spectral solvers, boosted frame, or electromagnetic mesh refinement: WarpX.
- Dense plasmas where the Debye length cannot be resolved: an implicit code, such as EDIPIC-1D or WarpX's implicit solvers.
- Coulomb collisions between charged particles, or an external R, L, C circuit: not in VEXPACE.

Other limits of VEXPACE: conformal walls are experimental and run on the CPU in one process; the absorbing layer reflects more than a
PML at oblique incidence; collisions need the electrostatic solver;
surface impedance cannot be combined with electrode voltages.

## 8. Adding a method

Write it from a paper and cite the paper in the file header. Add a test in `tests/`, a benchmark in `benchmarks/` against theory
or another code, a row in this file, and a line in `RELEASE_NOTES.md`.
