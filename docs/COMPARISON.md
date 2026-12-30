# VEXPACE compared with other PIC codes

For a list of all methods in VEXPACE and a short table of what differs from WarpX and EDIPIC, see
[Methods list](METHODS.md).

## Feature overview

The entries for the other codes reflect their public documentation as generally known. Check each code's own documentation for current details.

| | **VEXPACE** | WarpX | XOOPIC | MAGIC (2D) |
|---|---|---|---|---|
| Language / install | Pure Python + Numba, `pip install` | C++/AMReX (+ Python PICMI), compiled | C++, X11 GUI, compiled | Commercial, Windows |
| Geometries | 1D-Z, 2D-ZY, 2D-RZ | 1D, 2D-XZ, RZ (multi-mode), 3D | 2D XY, RZ | 2D XY / RZ / Rθ, 3D (MAGIC3D) |
| ES solver | scikit-fem FEM (Q1/P1), dielectrics, conductors | MLMG multigrid, embedded boundaries | Multigrid / DADI | Poisson (quasi-static) |
| EM solver | Yee FDTD, charge-conserving (Esirkepov) | Yee, CKC, PSATD, hybrid | Yee | Yee-type (several variants) |
| Conductors | staircase (painted shapes); conformal cut cells with sharp-corner correction in 2D EM (experimental); surface impedance | embedded boundaries (cut cells) | staircase | conformal / staircase |
| Emission models | SCL (Gauss), FN, thermionic+Schottky, photo, beam, secondary; on object surfaces | flux injection from planes or embedded boundaries, plasma loading; other laws via Python | Gauss/SCL, FN, beam, secondary | explosive, FN, thermionic, photo, secondary, beam, gyro |
| Absorbing / ports | graded matched layer, TEM port, laser antenna | PML, Silver-Müller, laser antenna | Port, absorbing | FREESPACE, PORT (TEM, voltage) |
| Collisions / MCC | MCC with a uniform gas (electrostatic) | yes (MCC, binary, DSMC) | yes (MCC) | yes (gas models) |
| Parallel | Numba threads, NVIDIA GPU (option), MPI particle decomposition, sweeps | MPI + OpenMP/GPU, AMR | serial | parallel |
| GUI / workflow | **COMSOL-style model builder, live monitor, post-processing, parametric sweeps** | input files / Python | X11 interactive | MAGIC GUI / MCL files |

## Algorithm-by-algorithm comparison with WarpX

WarpX is a benchmark reference. VEXPACE implements the published numerical
methods in its own code; only the Ar and He cross-section tables come from the
WarpX project ([third-party notices](../THIRD_PARTY_NOTICES.md)).
This table compares numerical formulations in the specified configurations,
not literal source identity. Benchmark agreement is not proof of identical
behavior in every configuration.

| Component | WarpX | VEXPACE | Verdict |
|---|---|---|---|
| Yee FDTD, Cartesian 1D/2D | `EvolveB/E.cpp`, `CartesianYeeAlgorithm.H` | `fields/fdtd.py`, `fdtd_kernels.py` | **same stated numerical formulation** (same staggering and stencils; ZY uses a left-handed (z, y, x) basis with matching curl signs) |
| Yee FDTD, RZ m = 0, off axis | `CylindricalYeeAlgorithm.H` (`UpwardDrr_over_r`, `DownwardDrr_over_r`) | same kernels, `rz=True` | **same stated numerical formulation** |
| RZ on-axis E_z | 4·B_θ/dr with the π·dr²/3 axis volume | 3·B_θ/dr with the same volume (Verboncoeur 2001, exact discrete Gauss law on the axis); 4 if *RZ axis volume correction* is off | **different, documented**: VEXPACE keeps the Gauss-consistent factor |
| Loop order | push, deposit, filter J, B½, E, B½ (`OneStep_nosub`) | push, boundaries, emission, deposit, (filter J), B½, E, B½ | **similar numerical method, with noted differences**. WarpX applies particle boundaries/injection after the field solve, VEXPACE before deposition, so absorbed particles deposit up to the wall. |
| Time step, EM | `ComputeDt`, RZ uses the 1.2105/dr² limit, cfl 0.999 | same formulas (RZ 1.2105/dr² term), default cfl 0.95 | **same stated numerical formulation**; VEXPACE's default CFL is more conservative |
| Esirkepov current deposition (1D, 2D, RZ) | `doEsirkepovDepositionShapeN` + RZ volume scaling | `kernels.esirkepov_*` (closed form) | **same stated numerical formulation** for linear shape (VEXPACE: linear/CIC only) |
| J filter | bilinear 1-2-1, on by default in Cartesian EM (`warpx.use_filter`) | *Current filter passes* (`current_filter`), default 0 | **same stated numerical formulation** when enabled (benchmark 29; Gauss law exact for the filtered charge, unit test) |
| Field gather | `doGatherShapeN`, energy-conserving (Galerkin) by default | `gather_ec_yee_*` (EM default), `gather_nodal_*` | **same stated numerical formulation** in EM. ES default is momentum-conserving: the Gauss-law SCL emitter is 2–4 % more accurate with it (see THEORY §3); EC is available. |
| Pushers Boris / Vay / Higuera–Cary, −dt/2 start, RZ rotation | `UpdateMomentum*.H`, `UpdatePosition.H`, `PushP(-dt/2)` | `kernels._momentum`, `push_fields_*`, `gather_push_*` | **same stated numerical formulation** (benchmark 26: 1e-8…1e-15) |
| Field boundaries | PEC (`WarpX_PEC.cpp`), periodic, split-field PML outside the domain (not in RZ FDTD), Silver–Müller | PEC, PMC, periodic; graded matched-loss absorbing layer inside the domain (also in RZ) | PEC/periodic **similar numerical method, with noted differences**; absorber **different** (more reflection at oblique incidence than a PML; benchmark 11) |
| Particle boundaries | absorb, reflect, periodic, thermal (`ParticleBoundaries_K.H`) | absorb (with the current deposited up to the wall), reflect, periodic | **similar numerical method, with noted differences** (no thermal reflection in VEXPACE) |
| Laser antenna | antenna macro-particles depositing J (`LaserParticleContainer`), Gaussian profile with 1/e field duration, cos phase | current sheet J = −2ε0·c·E at a node (`sources/em_sources.py`), FWHM-intensity duration, sin phase | **different implementation**, same emitted sheet strength. Convert τ_WarpX = τ_FWHM/√(2 ln 2) when comparing. |
| Electrostatic solver | MLMG finite differences (5-point) | scikit-fem FEM (Q1, r-weighted), direct solver, conductors/dielectrics painted | **different** (both 2nd order; benchmarks 01, 17, 18 agree with WarpX) |
| Conformal walls | `ect` solver with embedded boundaries; one straight cut per cell | `fields/open_conformal.py`, `fields/metal_corners.py`: cut cells, small ones merged with a neighbour, singular field at sharp corners corrected | **different**; both approach the same result as the mesh is refined (`benchmarks/warpx_conformal`, `benchmarks/warpx_spr`); see [Conformal walls](CONFORMAL_WALLS.md) |
| Emission | flux injection from planes or embedded boundaries | Gauss-law SCL, Fowler–Nordheim, thermionic + Schottky, photo, beam (charge-conserving) | **different**: emission laws that react to the surface field are built into VEXPACE only |
| Initial fields | zero unless `initialize_self_fields` | ES: Poisson; EM: Poisson-initialised by default (`initial_field = none` for WarpX-like start) | **different default**, selectable |

The software architectures differ; reported benchmark agreement applies to the tested configurations only.

## Code-to-code results

### WarpX

Identical problems (benchmarks 16–19, 26, 30, 31 and the `benchmarks/warpx_*` folders) were run with WarpX 26.12 (1D, 2D and RZ executables; the trajectories of benchmark 26 are from WarpX 26.09):

| Problem | Compared quantity | Difference |
|---|---|---|
| 1D ES two-stream instability | growth rate, saturation energy | 0.04 %, 4 % |
| 1D ES Pierce diode at J_CL | potential profile φ(z) | 0.05 % of V |
| RZ ES space-charge beam expansion | beam edge radius a(z) | ≤ 1.4 % |
| 1D EM beam-driven plasma wake (both with WarpX defaults: J filter + energy-conserving gather) | E_z line-out behind the bunch | 0.06 % of E_lin |
| single-particle pushers (Boris, Vay, Higuera–Cary) | trajectories in gyration, E×B, relativistic E×B (γ = 20) | 1e-8 … 1e-15 of the path |
| planar smooth-bore magnetron gap (2D, B = 0.6 and 1.3 B_H) | potential across the gap, electrons in the gap | ≤ 1.2e-4 of V, ≤ 0.02 % |
| cylindrical (coaxial) smooth-bore magnetron gap (RZ, B = 0.6 and 1.3 B*) | potential across the gap, electrons in the gap | ≤ 1e-6 of V, ≤ 0.01 % |
| planar vane magnetron (2D EM, 170 kV, 0.16 T; `benchmarks/warpx_relativistic`) | frequency, gap charge, emitted current, anode current, cavity field | 0.0 %, 0.2 %, 1.6 %, 2.2 %, 3.8 % |
| relativistic coaxial diode (RZ EM, 300 kV; 20 to 60 cells in the gap) | anode current, gap charge | 2.6 to 1.5 %, 4.4 to 2.3 % |
| pulse in an elliptical metal cavity, conformal walls (`benchmarks/warpx_conformal`; 48 to 192 cells) | B at a point, rms | 5.8 to 0.11 % |
| electron slab onto a round rod, conformal walls (80 to 160 cells) | B at a point, rms; electrons left | 0.64 to 0.36 %; ≤ 0.03 % |
| reentrant SPR, conformal metal walls, 1,000 A/m (`benchmarks/warpx_spr`; 10 to 2.5 µm) | growth rate; frequency | −11 to −4 %; +0.2 to +0.05 % |

In the SPR the difference comes mostly from WarpX's mesh errors at the groove corners: its result moves toward VEXPACE's as the
mesh is refined, and VEXPACE's stays within 2 % on all four meshes.

For a grating with straight grooves, the power after saturation was compared as well. [Conformal walls](CONFORMAL_WALLS.md) explains
how the two conformal solvers differ and gives the results and their limits.

In the crossed-field comparisons (benchmarks 30, 31) WarpX's RZ solver needs r_min = 0, so its inner cathode is an embedded boundary held at −V; VEXPACE uses an annular domain. Both codes inject the same electron flux, use linear shape functions, the Boris pusher, energy-conserving gather and the same time step.

### EDIPIC

The electron-emitting-wall problems were run with EDIPIC-1D (benchmarks 35, 38 and 40, `benchmarks/edipic_compare`):

| Problem | Compared quantity | Difference |
|---|---|---|
| secondary-emission yields, 0 to 2000 eV, 0, 45 and 70° | three yield functions | < 1e-7 |
| plasma sheath with an emitting wall, γ = 0 to 0.9 | midplane potential; ion flux; electron flux | ≤ 1.1 %; ≤ 1.1 %; ≤ 1.7 % |
| two-plate multipactor, 120 and 200 V | growth per RF period | ≤ 2 % at 1 ps, ≤ 0.6 % at 0.25 ps |

### XOOPIC and MAGIC

XOOPIC and MAGIC are compared through published laws that those codes are commonly benchmarked against:

* Child–Langmuir (1D, relativistic), Lau's 2D strip law, and Langmuir–Blodgett coaxial flow;
* Hull cutoff;
* cavity eigenfrequencies;
* the A6 magnetron: π-mode cold test 2.313 GHz. The hot test at the experimental point (360 kV, 0.8 T; Bekefi & Orzechowski 1976) oscillates in the π mode at 2.10 GHz, 9 % below the measured ~2.3 GHz;
* Hull (planar; cylindrical after Lovelace & Ott) and Buneman–Hartree thresholds: the planar vane magnetron oscillates inside the Hull–BH window and stays quiet above the BH field;
* the Pierce diode instability: exact dispersion roots, as reproduced by XPDP1/XOOPIC.

See `benchmarks/results/VALIDATION_REPORT.md`.

## Roadmap

Planned additions:

* Refined meshes for the EM solver (the ES solver already has them).
* Collisions in EM runs.
* PML absorbing layers and the CKC / PSATD Maxwell solvers of WarpX.
* An Rθ geometry for cylindrical magnetrons.
* External circuits.
