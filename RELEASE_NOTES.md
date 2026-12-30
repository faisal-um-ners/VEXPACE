# Unreleased

- New docs/CONFORMAL_WALLS.md: how conformal walls work, how they differ from the conformal solver of WarpX, and the
  power after saturation of a copper and a lossless grating in both codes at 10 and 5 µm (`benchmarks/warpx_spr`).
  Documentation and benchmark scripts only; no result changes.
- Conformal walls run faster; results do not change (they agree with the previous version to round-off). The field step
  updates the whole grid once with the normal Yee kernels and then replaces only the cells beside walls; before, the
  in-plane fields of every cell were calculated a second time on one core. Particles beside a wall are found by compiled
  code, the others use the same combined push as stair-step runs, and the energy output no longer starts competing
  threads. On 2 cores a copper SPR (1000 x 510 cells) takes about 1.2 times as long as with stair-step walls, not 4
  times. With several particles per cell the ratio is 1.3 to 1.9 (before 2.6 to 3.6), and 3 for a space-charge-limited
  round diode (before 6). RZ, periodic and symmetry sides, and magnetic or conducting media keep the general field step
  and gain only in the particle part.
- New docs/METHODS.md: all methods in VEXPACE, where they are in the code, and what differs from WarpX and EDIPIC.
  docs/COMPARISON.md is brought up to date. Documentation and code comments only; no result changes.
- Conformal walls now correct the singular field at sharp metal corners, in 2D-ZY and 2D-RZ (docs/THEORY.md section 5).
  Resonances of structures with sharp edges came out too low on coarse meshes: the groove mode of a reentrant grating
  is now 0.04 % low at 10 µm, not 1.4 %. SPR growth rates change most: at 10 µm from 23.0 to 18.0 /ns with reentrant and
  from 15.4 to 6.2 /ns with straight copper grooves, close to the fine-mesh results. The time step is up to about 10 %
  shorter. Conformal runs without sharp metal corners, and all stair-step runs, do not change.
- New comparison with WarpX: a 35-groove reentrant SPR with conformal PEC walls (`benchmarks/warpx_spr`).
- New benchmark `benchmarks/bench_spr_mesh.py`: growth rate, frequency and start current of a 35-groove copper SPR at
  10 to 2.5 µm. With conformal walls the results hardly depend on the mesh. With stair-step walls a 10 µm mesh gives a
  growth rate about 1.25 times (reentrant grooves) to 3 times (straight grooves) too high. See the README, *Wall treatment*.
- *Coarse-mesh current correction* on conformal walls now takes into account how much of the first cell is open. The
  current was up to 7 % too high when a flat wall lay very close to a grid line (3.9 % at 0.1 cell, 13 cells across
  the gap); it is now within about 1 % for every wall position, and round cathodes improve too. Only conformal runs
  with the option on change.
- docs/THEORY.md section 5 explains the thin empty line in a spreading beam that runs along a grid line.
- Field maps of conformal runs (Live monitor, Results, animations, exported figures) now end at the true curved wall
  instead of the painted cells. This also works for runs saved earlier, and results do not change. Values at nodes
  behind the wall are no longer used for the colour scale or line cuts. Stair-step plots stay as they were.
- Conformal walls: the field on the grid edge between a very small cut cell and the neighbour it is merged with is
  now correct. Electrons fell back to a round space-charge-limited cathode at these places and left empty stripes in
  the beam; emission is now even. Results with conformal walls change where such cells exist: the test pulse in an
  elliptical cavity is within 0.1 % of WarpX on the finest mesh (it was 1.5 %), and frequency errors of metal cavities
  now fall with the square of the cell size. Stair-step runs do not change.
- New option for space-charge-limited emission: *Coarse-mesh current correction*, off by default. For flat cathodes
  and coaxial cylinders it brings the current within about 1 % of theory at 13 cells across the gap, instead of 7 to
  14 % too high. Round and tilted cathodes need conformal walls. Results with the option off do not change
  (benchmark 41, docs/THEORY.md section 4).
- Electromagnetic stair-step runs with electrodes held at set voltages: the voltage clamp no longer amplifies
  round-off when nothing but the electrodes fixes the potential (for example a periodic magnetron, or a coaxial
  diode fed by a port). A zero eigenvalue of the capacitance matrix was inverted. Of the examples, only the planar
  magnetron changes (averages by less than 1 %); the A6 magnetron does not.
- The relativistic diode example now uses *No voltage (PEC only)*. It held the cathode stalk at 0 V, which cancelled
  the 300 kV pulse from its TEM port. *Check model* warns when a TEM port is combined with held voltages.
- Conformal runs with constant electrode voltages write the potential `phi` of those voltages again. It was missing
  from the field files, the plots and the probes. Fields, particles and currents do not change.
- New comparison with WarpX: the relativistic diode and the planar magnetron (`benchmarks/warpx_relativistic`).
- The particle pushers, field gathering, charge and current deposition and the current filter are new code,
  written from the published equations (Boris 1970, Vay 2008, Higuera and Cary 2017, Esirkepov 2001, Birdsall and
  Langdon 1985; see docs/THEORY.md). They replace the routines that were adapted from WarpX. The numerical methods
  are the same, and results agree with the previous code to round-off. The argon and helium cross sections still
  come from WarpX's data repository and keep their credit.
- Faster runs. The largest gains are in 2D electromagnetic runs (field update, current deposition and smoothing in
  parallel compiled loops) and in 2D electrostatic runs without inner electrodes (new separable Poisson solver).
  Particles are pushed in vectorised blocks. Small 1D runs gain little.
- New benchmark 40: the two-plate multipactor against EDIPIC (growth factor per RF period within 2 %), also as
  the example `see_multipactor_edipic_1d.pic.json`. The sheath benchmark 38 averages 20 runs per code at a yield
  of 0.75 instead of 8, and its electron flux is now within 1.7 % of EDIPIC for every yield.
- 1D-Z: thermal emission (beam with a temperature, thermionic, space-charge-limited, photo) now gives electrons
  their thermal velocity along y too. It was zero, which matters when an applied B along x turns y into z.
- Secondary electrons now start with the velocity half a step behind the position, like all other particles, and
  are accelerated by the local field during their birth step. The energy error of each secondary was up to
  +-0.08 eV (2 eV secondaries, 100 V/mm, 2 ps); its average was zero. Runs with secondary emission change slightly.
- The benchmarks and WarpX comparisons were rerun with the current code. The A6 magnetron benchmark now also
  records the anode current. Figures show full axis labels and typeset symbols.
- The help text of *Field gathering* says which option to choose for electrodes drawn as objects.
- Electromagnetic stair-step runs with voltages on electrodes drawn as objects now use the full applied field at
  the electrode surface. It was halved there, because the field was averaged with the zero field inside the
  metal, so space-charge-limited currents were 30 to 50 % too low. Electrodes on the domain sides, "No voltage" runs,
  conformal walls and electrostatic runs do not change. Magnetrons with an electrode drawn as an object can change.
- Conformal walls now work for general problems, not only for copper polygons (stair-step results are unchanged):
  - every shape (circles, ellipses, annuli and expressions too) and every object material: conductor, surface
    impedance with its own conductivity per object, dielectric, absorber, lossy, macroscopic and vacuum;
  - 2D-RZ, with surface-impedance loss; periodic, symmetry and reflecting sides;
  - conductor voltages, all emitters with the field at the true surface, secondary electron emission, wave
    sources, and the self-field of loaded particles;
  - compiled particle code next to walls (about 100 times faster).
  - `benchmarks/bench_conformal.py` checks them against exact solutions and `benchmarks/warpx_conformal`
    against WarpX.
- **Wall treatment** selector in Study / Solver (2D-ZY electromagnetic): stair-step (default, unchanged) or
  the experimental conformal cut-cell walls, which could only be set in the JSON file before.
- The EM conductor / bias list has three entries with plainer names. *Floating* is no longer offered; files
  that use it still run as before.
- The Geometry tab draws the conformal (or grid-aligned) walls that the solver uses, with the metal filled
  up to them, or says why the mesh cannot represent them. *Show mesh* also shades the cut cells.
- Fixes for conformal walls:
  - A metal top on a grid line that ends inside a cell is now wall up to its corner. Its last few micrometres
    carried no wall loss, and a particle that hit them stopped the run.
  - Flat walls on grid lines no longer cut the cells beside them when a polygon carries 0.1 nm of padding.
    Full cells that touch metal only through a cut neighbour now get that wall too.
  - Particles loaded near a sloped wall are placed by the true wall instead of the painted cells; some
    started inside the metal and stopped the run.
  - A GPU setting falls back to the CPU, with a note in the log, instead of stopping the run.
  - Check model reports unsupported settings and geometry before the run. Secondary emission is refused in
    closed cavities too.
  - Shapely, which the open structure needs, is installed with the GUI.
- Secondary electron emission from domain walls and objects (conductor, surface impedance, dielectric,
  absorber): elastic reflection, inelastic backscattering and true secondaries with the Vaughan yield and
  EDIPIC's elastic peak (or constant coefficients), and ion-induced emission with a constant gamma, set per
  surface. All geometries and meshes; electrostatic, PIC-MCC and electromagnetic (legacy coupling) solvers.
  New history columns `Isee_<surface>`; wall currents are net of emitted electrons. Runs without it are
  unchanged bit for bit. See `docs/SEE.md`.
- SEE options: the revised Vaughan (1993) yield of coaxial multipactor studies, the planar cosine emission
  law, and weighted sampling (one secondary per impact carrying weight x yield). Defaults unchanged.
- Five SEE benchmarks (35-39 in the validation report): yields vs EDIPIC (10^6-electron beams and the
  yield functions themselves), ion-induced current balance, two-surface multipactor vs Hatch-Williams /
  Vaughan theory, a secondary-emitting sheath vs EDIPIC averaged over 8 runs per code, and coaxial
  multipactor (PEC and dielectric-loaded) reproducing Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508
  (2026), Fig. 2(a,b). Reference data and scripts: `benchmarks/edipic_compare/`, `benchmarks/iqbal2026/`.
- Examples for every SEE benchmark (`examples/make_see_examples.py`, `examples/see_*.pic.json`) and
  `examples/multipactor_parallel_plates_1d.pic.json`.

- New field solver `electrostatic_mcc` (Study / Solver): the electrostatic PIC solver plus Monte Carlo
  collisions with a neutral background gas in 1D-Z, 2D-ZY and 2D-RZ. Electron elastic, excitation (every
  channel) and ionization; ion isotropic and charge-exchange scattering; null-collision selection with
  exact thinning. Built-in Ar, He, Ne and N2 cross sections, or your own tables. See `docs/MCC.md`.
- Five examples (gas-filled diodes in 1D / ZY / RZ, a crossed-field gas diode, the Turner He CCP) and `benchmarks/bench_mcc.py`, `bench_mcc_ccp.py` (report in `benchmarks/results/mcc/`).
- Runs with `electrostatic` and `electromagnetic` are unchanged (bit-for-bit).
- Emission (beam, SCL, thermionic, field, photo; all solvers and geometries): the half-step velocity of a
  newly emitted particle is now set so that its leapfrog energy equals its birth energy. Before, a particle
  born in an accelerating surface field started with (1/8) m (a dt)^2 too little normal energy, so slow
  electrons returning to the emitter (crossed fields, RF gaps) could turn just above it and stay trapped.
  Results of other cases change only at the noise level.
- The MCC examples now emit a true Maxwellian flux (`velocity_version` 2); before, they were read as
  old-format files and emitted a colder half-Gaussian.
- Faster particle removal, coordinate conversion, boundary checks and MCC speed search (compiled and
  parallel loops); results are bit-for-bit unchanged.
- New benchmark `benchmarks/warpx_crossed_field_2d/`: 2D crossed-field diode, VEXPACE vs WarpX.
- MCC gases are found automatically: every gas folder in `picstudio/mcc/gases/`, `$VEXPACE_GAS_PATH` and
  `~/.vexpace/gases/` appears in the background-gas list. `python -m picstudio.mcc` lists them and
  `--check FOLDER` checks a new one. The LXCat converter takes `--ion-energy lab`. How to add a gas:
  `picstudio/mcc/gases/README.md`.

# VEXPACE 1.3.0

First public release of VEXPACE (Virtual Experiments in Plasma and Computational Electrodynamics).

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
