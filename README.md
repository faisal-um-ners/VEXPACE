<p align="center"><img src="docs/images/vexpace_logo.png" alt="VEXPACE" width="420"></p>

<h1 align="center">VEXPACE</h1>
<p align="center"><a href="https://faisal-um-ners.github.io/VEXPACE/">Website &amp; interactive user manual</a> · <a href="https://faisal-um-ners.github.io/VEXPACE/examples.html">Browse examples</a></p>
<p align="center"><b>Virtual Experiments in Plasma and Computational Electrodynamics</b><br>
A Particle-in-Cell Simulation Framework for Plasma and Vacuum Electronics</p>

<p align="center">
<a href="LICENSE"><img alt="License: Personal and Internal Use" src="https://img.shields.io/badge/license-Personal%20%26%20Internal%20Use-blue.svg"></a>
<img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-blue.svg">
<img alt="Validation: 206/206" src="https://img.shields.io/badge/validation-206%2F206%20passed-brightgreen.svg">
</p>

VEXPACE is a particle-in-cell (PIC) code for space-charge-limited flow, electron beams, plasmas and vacuum
electron devices. It is written in Python with Numba-compiled kernels and comes with a model-builder
graphical interface, a command-line runner and a Python API.

| Geometry | Electrostatic | Electromagnetic |
|---|---|---|
| **1D-Z** (planar) | finite elements (scikit-fem [[1]](#references), P1) | Yee FDTD, charge-conserving |
| **2D-ZY** (Cartesian, per unit depth) | Q1 graded bands or P1 local triangular meshes | Yee FDTD, all six field components |
| **2D-RZ** (axisymmetric) | Q1 / local P1 finite elements with r-weighted weak form | cylindrical Yee FDTD with exact on-axis update |

<p align="center"><img src="docs/images/gui_model_builder.png" alt="VEXPACE model builder" width="900"></p>

## Features

- **Model builder.** Parameters and expressions in every field, geometry objects (rectangles, circles,
  ellipses, annuli, polygons, implicit shapes) as conductors with V(t), dielectrics, absorbers, resistive
  loads of prescribed Q, or vacuum. Every settings form explains each input.
- **Electrostatic mesh.** Graded refinement along z or y/r, plus manually prescribed 2D rectangles and
  polygons with safety buffers and graded transitions. The local triangular mesh is fixed before PIC.
- **Emission.** Space-charge-limited (Gauss's law), Fowler–Nordheim (Murphy–Good), thermionic
  (Richardson–Dushman with Schottky lowering), photoemission and prescribed beams, from segments or from
  the whole surface of a conductor. [Secondary electron emission](docs/SEE.md) from walls and objects
  (Vaughan yield with elastic / inelastic / true channels as in EDIPIC, ion-induced γ).
- **Particles.** Boris, Vay and Higuera–Cary pushers; energy- or momentum-conserving gather; species motion
  in the applied fields or confined to one direction (the infinite-magnetic-field limit along z or y).
  An opt-in [work-centered EM coupling mode](docs/WORK_CENTERED_COUPLING.md) pairs particle work with
  native current work, including prescribed bias, fractional births and absorbing-surface impacts.
- **Fields.** Uniform, analytic, coil and solenoid fields; laser antennas, plane waves and TEM ports;
  graded absorbing layers; electrodes held at their potentials in electromagnetic runs.
- **Diagnostics.** Currents on every electrode, point and line probes (minimum, maximum and average along a
  line), Poynting power, frequency-resolved boundary power (2D-ZY EM), field and phase-space
  snapshots, spectra, beam envelope and emittance, animations.
- **Performance.** Numba-threaded kernels, MPI particle decomposition and parallel parametric sweeps.
- **Validation.** 206 checks (all passing) against analytic theory, published results and the WarpX and EDIPIC codes
  ([validation report](benchmarks/results/VALIDATION_REPORT.md)).

## PIC-MCC: electrostatic PIC with Monte Carlo collisions (1D-Z, 2D-ZY, 2D-RZ)

**Study / Solver › Field solver** offers `electrostatic`, **`electrostatic_mcc`** and `electromagnetic`.
`electrostatic_mcc` is the electrostatic solver plus Monte Carlo collisions (MCC) of electrons and ions
with a uniform neutral background gas. Runs with the other two solvers are bit-for-bit unchanged.

**How it works.** The gas (pressure p, temperature T, density n_g = p / k_B T) is a fixed background,
not particles. Every time step:

1. PIC as before: deposit charge, solve Poisson's equation (finite elements), gather E, push (Boris),
   apply the wall boundaries, emit.
2. Collision test: a particle of energy ε and speed v collides with probability
   P = 1 − exp(−n_g σ_T(ε) v Δt), σ_T the sum of the enabled cross sections. To avoid evaluating every
   particle, a bound ν_max ≥ n_g σ_T v picks binomial(N, 1 − e^(−ν_max Δt)) candidates and each
   candidate is accepted with P / P_max (null collision with exact thinning: every particle still
   collides with exactly P).
3. The process is chosen in proportion to the cross sections and the velocity is changed:

| Process | Rule |
|---|---|
| e elastic | isotropic in the centre-of-mass frame with the atom at rest, mean loss 2mM/(m+M)² per collision |
| e excitation | every channel of the gas, loss of that channel, isotropic |
| e ionization | E_iz lost, the rest shared equally by two isotropic electrons; an ion at the gas temperature is born at the same point (both new particles carry the parent's weight) |
| ion isotropic / backscatter | against a neutral drawn from the gas Maxwellian, centre-of-mass energy tables; backscatter of the parent ion is resonant charge exchange |

These are the rules of WarpX's background MCC (and of the `pic1d.py` crossed-field code).

**1D-Z, 2D-ZY and 2D-RZ.** Collisions change only velocities (and add particles at the parent's
position), so one 3V collision kernel serves all three geometries. Every particle carries three velocity
components in a local orthonormal frame: (u_z, u_x, u_y) in 1D-Z (1D3V, weights per unit area),
(u_z, u_y, u_x) in 2D-ZY (2D3V, per unit depth) and (u_z, u_r, u_θ) in 2D-RZ (2D3V, weights are real
particles including 2πr). Isotropic scattering does not depend on the frame, so the kernel is the same;
in RZ the pusher then carries the new u_r, u_θ around the axis as for any other particle.

**Gases.** Built in: **Ar** and **He** (WarpX MCC tables; He is the Turner benchmark set), **Ne** (LXCat
Biagi-v7.1, Piscitelli–Phelps ions) and **N2** (LXCat IST-Lisbon, Phelps ions). More gases: put a folder
of tables in `~/.vexpace/gases/<Name>/` and it appears in the background-gas list; `python -m picstudio.mcc`
lists what is installed. Format, where to download cross sections (LXCat, warpx-data) and the LXCat
converter: [picstudio/mcc/gases/README.md](picstudio/mcc/gases/README.md#adding-a-gas). Settings and
limits: [docs/MCC.md](docs/MCC.md).

**CCP benchmark.** The standard 1D capacitively coupled helium discharge of Turner et al., Phys. Plasmas
20, 013507 (2013) [1], case 1 (6.7 cm gap, 450 V at 13.56 MHz, 30 mTorr He, 128 cells, 512 particles per
cell, Δt = 1/(400 f)), run for the full 1280 RF cycles with the ion density averaged over the last 32
(`python benchmarks/bench_mcc_ccp.py`, example `ccp_helium_turner_1d`):

<p align="center"><img src="benchmarks/results/mcc/ccp_turner_case1.png" alt="Turner CCP case 1: VEXPACE vs benchmark" width="640"></p>

| Time-averaged ion density n_i(z) vs Turner et al. (2013) | VEXPACE |
|---|---|
| RMS relative difference (interior nodes) | **1.2 %** |
| Largest difference at any node | 3.8 % |
| Peak density / benchmark peak (1.405 × 10¹⁴ m⁻³) | 1.024 |
| Run time (1280 cycles, 512 000 steps, Apple-silicon Mac, conda env `tfgpu`) | 27 min |

**Other checks** (`python benchmarks/bench_mcc.py`, [full report](benchmarks/results/mcc/MCC_REPORT.md)):

| Check (1D-Z, 2D-ZY, 2D-RZ unless noted) | Result |
|---|---|
| Electron collision probability per step, constant σ, vs 1 − e^(−nσvΔt) | −0.15 % |
| Elastic energy loss per collision vs 2mM/(m+M)² | +0.09 … +0.16 % |
| Energy and charge bookkeeping, e–Ar excitation + ionization | 10⁻¹¹ relative; e and ion births equal |
| Ion–neutral collision probability of ions at rest (Maxwellian neutrals) | +0.7 … +1.2 % |
| Ar⁺ thermalization in Ar (charge exchange) vs 3/2 k T | −0.4 … +0.4 % |
| `electrostatic_mcc` without colliding species vs `electrostatic` | bit-identical |
| Crossed-field Ar diode vs the independent 1D code `pic1d.py` (1D): collisions and anode collection per electron / self-consistent anode current | +0.6 … +1.3 % / −9.0 % |
| Turner et al. (2013) He CCP case 1 (1D), ion density | 1.2 % RMS |

**31 / 31 checks pass.** Existing examples run without MCC give bit-identical histories, fields and
particles to the code before PIC-MCC was added.

**2D crossed-field diode vs WarpX.** The magnetically insulated diode (d = 1 mm, 100 V, B = 1.2 B_H,
0.1 eV Maxwellian emission, 200 × 100 cells, 16 macro-electrons per cell per step, 100 ns, vacuum) run in
VEXPACE 2D-ZY and in WarpX 2D with the same setup; a 100 mTorr argon (MCC) case is in the same benchmark
([benchmark](benchmarks/warpx_crossed_field_2d/README.md)):

The live monitor of the VEXPACE run at 10 ns: E_y along the periodic direction (the spoke forming),
z–v_z phase space of the electron hub, particle positions and the electrode currents:

<p align="center"><img src="docs/images/gui_crossed_field_live.png" alt="2D crossed-field diode in the VEXPACE live monitor at 10 ns" width="900"></p>

The same diode with argon at 100 mTorr (`electrostatic_mcc`), also at 10 ns. Collisions break the
magnetic insulation: electrons now reach the anode (I_anode ≈ −110 mA/m, more than the 80 mA/m emitted
because ionization adds electrons), the cathode return current falls to zero and Ar⁺ ions fill the gap,
while in vacuum I_anode stays at 0:

<p align="center"><img src="docs/images/gui_crossed_field_live_100mtorr.png" alt="2D crossed-field diode with 100 mTorr argon in the VEXPACE live monitor at 10 ns" width="900"></p>

VEXPACE vs WarpX:

<p align="center"><img src="benchmarks/warpx_crossed_field_2d/results/cmp_overview.png" alt="Crossed-field diode in vacuum: currents and phase space, VEXPACE vs WarpX" width="100%"></p>

| Window | Cathode return current / emitted, VEXPACE | WarpX | Macro-electrons, VEXPACE | WarpX |
|---|---|---|---|---|
| 0–10 ns | 0.789 | 0.792 | 0.92 M | 0.95 M |
| 10–30 ns | 0.811 | 0.814 | 3.16 M | 3.18 M |
| 30–60 ns | 0.966 | 0.966 | 5.17 M | 5.17 M |
| 60–100 ns | 0.996 | 0.997 | 5.37 M | 5.39 M |

The hub's current oscillations follow each other cycle by cycle up to about 45 ns; both codes then
develop the same m = 1 spoke along the E × B direction.

With argon at 100 mTorr (electron elastic, excitation, ionization; Ar⁺ isotropic and backscatter; the same
cross-section tables in both codes), run to 40 ns:

<p align="center"><img src="benchmarks/warpx_crossed_field_2d/results_gas/cmp_gas_overview.png" alt="Crossed-field diode with 100 mTorr argon: currents and phase space, VEXPACE vs WarpX" width="100%"></p>

| Window | Anode current / emitted, VEXPACE | WarpX | Electrons, VEXPACE | WarpX | Ar⁺ ions, VEXPACE | WarpX |
|---|---|---|---|---|---|---|
| 0–10 ns | 1.038 | 1.049 | 1.10 M | 1.11 M | 0.98 M | 0.99 M |
| 10–20 ns | 1.426 | 1.427 | 1.46 M | 1.46 M | 4.07 M | 4.08 M |
| 20–30 ns | 1.508 | 1.509 | 1.67 M | 1.67 M | 8.03 M | 8.06 M |
| 30–40 ns | 1.558 | 1.560 | 2.21 M | 2.22 M | 12.9 M | 13.0 M |

**Why the gas case agrees so closely, and vacuum less so.**

With argon at 100 mTorr:

1. Both codes get the same inputs: geometry, emitted current, 0.1 eV Maxwellian emission, B field, mesh, and
   the same argon cross-section tables, which set the collision and ionization rates.
2. Every electron collides many times. Collisions break the magnetic insulation, and the current is set by
   these rates, not by the growth of random fluctuations, so the result does not depend on the noise.
3. The plotted quantities are sums over millions of macro-particles (and a 10-row running mean for the
   currents), so the statistical noise is below 1 %, thinner than the plotted line.

In vacuum nothing damps the electron hub: it is unstable, and the instability (the current oscillations and
the m = 1 spoke) grows from the particle noise. The noise is different in the two codes (different random
numbers and floating-point round-off), so the phase of the oscillations drifts apart once they are large,
after about 45 ns. The averages (cathode return current, particle count) still agree, but the curves no
longer follow each other cycle by cycle.

Phase space and details: [benchmark](benchmarks/warpx_crossed_field_2d/README.md#results-argon-100-mtorr).

**References**

1. M. M. Turner, A. Derzsi, Z. Donkó, D. Eremin, S. J. Kelly, T. Lafleur and T. Mussenbrock,
   "Simulation benchmarks for low-pressure plasmas: capacitive discharges", *Phys. Plasmas* **20**, 013507
   (2013), [doi:10.1063/1.4775084](https://doi.org/10.1063/1.4775084). Benchmark ion density of case 1, as
   tabulated in the WarpX capacitive-discharge example
   ([BLAST-WarpX/warpx](https://github.com/BLAST-WarpX/warpx), `Examples/Physics_applications/capacitive_discharge`).
2. Ar and He cross sections: WarpX MCC data ([BLAST-WarpX/warpx-data](https://github.com/BLAST-WarpX/warpx-data));
   Ne and N2: LXCat ([www.lxcat.net](https://www.lxcat.net)), Biagi-v7.1 and IST-Lisbon databases.
   Full list in [picstudio/mcc/gases/README.md](picstudio/mcc/gases/README.md).

## Secondary electron emission

Every surface that absorbs particles (domain sides set to *absorb*, and conductor, surface-impedance,
dielectric or absorber objects) can emit secondary electrons; switch on **Secondary electron emission** in
its settings. The model is the one of the bounded-plasma code EDIPIC:

- **electron-induced**, three channels: elastic reflection, inelastic backscattering and true secondaries,
  with the energy- and angle-dependent Vaughan yield (δ_max, E_max, E_0, smoothness) and EDIPIC's
  low-energy elastic peak, or constant coefficients;
- **ion-induced**: a constant yield γ above a threshold energy;
- emission laws: Lambertian with a flux-Maxwellian spectrum, EDIPIC's own law, cold normal emission
  (multipactor theory) or the planar cosine law of coaxial sheet models;
- the revised Vaughan (1993) yield of coaxial multipactor studies, and **weighted** sampling (one
  secondary per impact carrying weight × yield) for discharges that grow by orders of magnitude; by default
  each secondary keeps the weight of the particle that made it.

It works in all geometries and meshes with the electrostatic, PIC-MCC and electromagnetic solvers. Wall and
object currents are net of the emitted electrons, `Isee_<surface>` records the emitted current, and charged
dielectrics keep only the net charge. Six benchmarks (35–40), each also an example project: the yield
channels in PIC against EDIPIC's own yield functions (yield functions to 10⁻⁷; PIC channels within 0.8 %, totals within 0.1 %), ion-induced current balance (within 0.7 %),
two-surface multipactor growth against the Hatch–Williams / Vaughan resonance theory (−0.09 % / +0.01 % at 120 / 200 V), a
secondary-emitting plasma sheath against EDIPIC on the same problem, averaged over 8 to 20 runs in each code
(potentials within 1.1 %, ion flux within 1.1 %, electron flux within 1.7 %, virtual cathode above the Hobbs–Wesson critical yield), the two-plate multipactor against EDIPIC
(growth factor per RF period within 2.0 % at a 1 ps step, 0.6 % at 0.25 ps), and coaxial multipactor against
Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508 (2026) (lower threshold within 1.4 % of the paper's sheet model, dielectric factor 1 + 1/ε_r within 1.2 %, 39 of 40 chart columns on the paper's threshold within one grid step). Details: [docs/SEE.md](docs/SEE.md).
Examples: `examples/see_*.pic.json` and `examples/multipactor_parallel_plates_1d.pic.json`.

<p align="center"><img src="benchmarks/results/38_see_sheath_edipic.png" alt="SEE sheath, VEXPACE vs EDIPIC" width="900"></p>

**Coaxial multipactor, reproducing Iqbal et al. 2026, Fig. 2(a,b).** A coaxial line with a 2–3 mm vacuum
annulus, plain metal (a) and with an ε_r = 4.6 dielectric annulus at 3–4.5 mm (b), run in 2D-RZ with the
paper's yield, emission law and weighted sheets. Colour: VEXPACE growth per RF period where above 1, on the
paper's grid (20 f·d × 50 voltages); circles: the paper's lower threshold, read from its figure. Right: the
lower threshold from VEXPACE (×), from an independent implementation of the paper's sheet model (dashed)
and from the paper (circles).

<p align="center"><img src="benchmarks/results/39_see_coax_iqbal2026.png" alt="Coaxial multipactor, VEXPACE vs Iqbal et al. 2026" width="900"></p>

## Guided source design

Select a **beam** under **Emission** and choose **Velocity distribution…** to set the emitted
**current-flux distribution P(vₙ)** of the normal speed (vₙ ≥ 0, in m/s): cold, thermal Maxwellian
flux, truncated Gaussian, uniform-flux waterbag, uniform-phase-density waterbag, trapezoid or a table,
plus independent transverse spreads. The live plot shows P(vₙ) and the transmission T(b) over a
potential barrier. **Particle Loading** offers cold, Maxwellian, waterbag, trapezoid or tabulated
offsets about the drift. **Current pulse…** creates square, trapezoid (rise / flat top / fall),
Gaussian (FWHM, cutoff), sin² and tabulated pulses and pulse trains in real time units, set by peak
current density or charge per area. The emitter samples J at the middle of each step with the
solver's own dt, so no time-step parameter is needed in J(t). Older models are converted
automatically. See the [step-by-step source guide](docs/SOURCE_DESIGNER.md) and the
[equations](docs/BEAM_PULSES_DISTRIBUTIONS.md). The [checked pulse examples](docs/PULSE_EXAMPLES.md)
include square, trapezoid and Gaussian 1D pulses, RZ and ZY cases with local mesh refinement, and a
space-charge-barrier case.

## Results

### Field-only electrostatics: two-cylinder lens

VEXPACE also solves pure electrostatic problems without particles. The example `two_cylinder_lens_rz` is the
classic immersion lens: two coaxial tubes of radius R at V₁ = 0 and V₂ = 1 kV with a gap of 0.1 D, on a mesh
refined at the gap and the tube walls [[2, 3]](#references). Along the axis the potential agrees with the
exact series solution to 3×10⁻⁴ V₂ and the peak field to 0.2 %.

<p align="center"><img src="docs/images/lens_validation.png" alt="Two-cylinder lens: axial potential and field versus the exact series" width="900"></p>

For a run without particles the live monitor shows the potential map, the line-probe profiles φ(z) and E_z(z)
on the axis, and a second field component.

<p align="center"><img src="docs/images/gui_lens_live.png" alt="Two-cylinder lens in the live monitor" width="900"></p>

### Limiting current of small emitters

Space-charge-limited flow from a strip (2D-ZY) and a disk (2D-RZ) emitter with injection energy
Δ·eV₀ = 25 eV at V₀ = 2.5 kV, following Lau et al. (2026) [[4]](#references). The Geometry tab previews the
mesh before the run; manual 2D polygons and rectangles can resolve the beam, the cathode and possible
return paths. The live monitor shows the axial potential and its minimum, phase space, particles and the
history of φ_min. The stationary reference solver agrees with the matched strip POISSON values within
0.25%; the [local P1 checks](docs/LOCAL_MESH_VERIFICATION.md) give errors of 0.054–0.206% for three cases.
These stationary comparisons are separate from the below/above-limit PIC behavior shown here.

**Mesh setup in VEXPACE (full domain).** Both electrodes and periodic sides are visible. A prescribed
polygon envelope and cathode rectangle provide a fine
interior, safety buffers and a coarser surrounding mesh. This is a setup preview; the two live-monitor
images below retain the original graded-mesh PIC runs.

<p align="center"><img src="docs/images/gui_diode_local_mesh.png" alt="VEXPACE Geometry view: manual 2D polygon and rectangular cathode refinement" width="900"></p>

**Below the limit (strip, J = 0.96 J_max).** The flow is steady: φ_min settles at −4.6 V, well above
−Δ·V₀ = −25 V, and the whole current reaches the anode.

<p align="center"><img src="docs/images/gui_diode_strip_zy.png" alt="Strip emitter below the limiting current" width="900"></p>

**Above the limit (disk, J = 1.04 J_max).** The potential minimum reaches −Δ·V₀, a virtual cathode forms and
oscillates around φ_min ≈ −25.5 V (FFT inset: peak at 7.8 GHz), and part of the current returns to the cathode.

<p align="center"><img src="docs/images/gui_diode_disk_rz.png" alt="Disk emitter above the limiting current" width="900"></p>

Examples: `yylau_2026_strip_caseA_zy` (below the limit) and `yylau_2026_disk_virtual_cathode_rz` (above it); geometry,
normalisation and the limiting-current equation (their Eq. 7) are those of Ref. [[4]](#references).

### Manual mesh refinement for electrostatics

Small emitters require fine resolution near injection, potential barriers and returning electrons, while
the surrounding field still needs a well-resolved background. **Mesh Refinement** provides three choices:

- **Along z / Along y:** the existing graded bands on a tensor-product Q1 mesh.
- **2D:** a filled **rectangle** or **polygon** with a chosen cell size, a **Safety buffer outside** and a
  **Growth ratio outside**. Regions combine using the finer requested size; the rest of the domain keeps
  the resolution set in **Domain & Mesh**.

In 2D mode, VEXPACE builds conforming P1 triangles, solves Poisson on those triangles, deposits particle
charge with their shape functions and gathers the electric field from the same potential. Prescribe the
expected electron region before PIC, including room for transverse spreading and cathode returns. The
mesh stays fixed during the run; a refinement outline guides resolution and does not confine particles.
Emitter endpoints are fitted locally at the boundary without adding an unwanted line across the domain.

The comparison below uses actual rectangle/polygon meshes at d = 1 cm. The strip mesh has **29,954
triangles** and the disk mesh **18,192**. A uniform P1 mesh with the same smallest leaf widths
(31.25 µm × 39.06 µm) needs **655,360** and **327,680** triangles, respectively: **21.9×** and **18.0×**
more. Panel **a** shows the full strip domain with both electrodes and periodic sides; the dashed frame
marks the near-emitter detail in **b**. Panel **c** compares full-domain element budgets. These are element
counts, not measured runtime speedups; the uniform references use the same four-triangle center-fan construction.
All three panels have equal display dimensions; panel a uses separate coordinate scales to show the full domain.

<p align="center"><img src="docs/images/mesh_refinement.png" alt="Full-domain local triangular mesh, near-emitter polygon/rectangle detail, and strip/disk element budgets" width="1000"></p>

Refinement is available for **2D-ZY and 2D-RZ electrostatics**; use a gentle transition (growth 1.05–1.2)
and check mesh convergence. Local P1 runs require **smoothing = 0**. With the electromagnetic solver,
**Check model** and **Run** reject enabled refinement: the implemented Yee update and charge-conserving
deposition require a **uniform grid**.

Ready-to-edit examples: [`local_mesh_confined_strip_zy`](examples/local_mesh_confined_strip_zy.pic.json)
and [`local_mesh_b0_envelope_zy`](examples/local_mesh_b0_envelope_zy.pic.json). See the
[mesh guide](docs/LOCAL_MESH.md), [verification records](docs/LOCAL_MESH_VERIFICATION.md) and
[figure generator](docs/make_mesh_refinement.py) for settings and reproduction.

### Planar vane magnetron

A six-cavity planar vane magnetron at 170 kV and 0.16 T. It is a generic design made for VEXPACE, not a
reproduction of a particular device: the operating point lies between the relativistic planar Hull cutoff
(0.150 T) and the π-mode Buneman–Hartree field (0.180 T) [[6, 7]](#references), and the periodic geometry is the
planar analogue of the recirculating planar magnetron [[8]](#references) (model shown at the top of this page). Space-charge-limited emission from the cathode at y = 0 forms three spokes; the cavity field
grows from noise, locks into the π mode and saturates at about 35 MV/m and 5.70 GHz, 2.4 % below the cold-test
frequency. A resistive load in one cavity sets the loaded Q to 250.

The model: cathode at y = 0 (red, emitting over the full period), anode block with six vane cavities above the
1 cm interaction gap, periodic side boundaries, the loss port in cavity 1 and two field probes, on a uniform
240 × 90 Yee mesh (0.25 mm cells).

<p align="center"><img src="docs/images/gui_magnetron_mesh.png" alt="Planar magnetron geometry and mesh" width="900"></p>

The live monitor at the end of the run (25 ns) shows E_z in the π mode, the phase space, the spokes and the
cavity-2 E_z probe.

<p align="center"><img src="docs/images/gui_live_monitor.png" alt="Planar magnetron live monitor at 25 ns" width="900"></p>

Example: `planar_magnetron_em`.

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/faisal-um-ners/VEXPACE.git
cd VEXPACE
pip install -e ".[gui]"          # add ",mpi" for MPI support
```

Installer scripts are also provided: `install/install_mac_linux.sh` (macOS and Linux),
`install/install_windows.bat` (Windows) and the double-click launcher `install/VEXPACE.command` (macOS).
Kernels are compiled by Numba on first use and cached.

### Optional GPU acceleration (NVIDIA)

VEXPACE runs on the CPU by default on macOS, Linux and Windows, exactly as before. On a computer
with an NVIDIA GPU you can opt in to a GPU backend for electrostatic and electromagnetic runs. It
uses the same algorithms in float64, reads the same `.pic.json` files and writes the same outputs;
nothing in a model selects the backend.

Install CUDA support next to the normal install (CUDA 12 covers GTX 10xx/Pascal such as the
GTX 1070, and all newer cards; CUDA 13 no longer supports Pascal):

```bash
conda install -c conda-forge numba-cuda "cuda-version=12"   # or: pip install -e ".[gpu]"
python -m picstudio info                                     # reports whether a GPU is usable
```

Choose the backend per run:

In the GUI, open **Settings → Parallel → Compute backend** and select **GPU**
with the detected device name, **CPU**, or **Auto**. The selection is saved in
the model. **Default** follows `VEXPACE_BACKEND` when set and otherwise uses
the CPU. An explicit command-line `--backend` overrides the saved choice.

```bash
python -m picstudio run model.pic.json                  # CPU (default)
python -m picstudio run model.pic.json --backend gpu    # GPU; falls back to the CPU with a warning
python -m picstudio run model.pic.json --backend auto   # GPU when usable, otherwise CPU
VEXPACE_BACKEND=auto python -m picstudio gui            # same switch for the GUI and Python scripts
```

On the GPU: particle field gathering and push (Boris, Vay, Higuera-Cary; ZY and RZ), the
electrostatic charge deposit and electromagnetic Esirkepov current deposit, the 2D Yee field update
and the surface-impedance (SIBC) update. On the CPU, unchanged: the Poisson solve, emission, particle
boundaries, sources, diagnostics, output, MPI and 1D Yee fields.

GPU and CPU results agree to round-off, not bit for bit (atomic deposits change the summation
order, as a threaded CPU run already does). Check a model on your own GPU with

```bash
python -m pytest -q tests/test_gpu_backend.py
python benchmarks/gpu_validate.py examples/spr_planar_copper_sibc_10um.pic.json --steps 500 --reference
```

which prints the CPU/GPU difference and the time per step. GeForce cards run float64 at 1/32
(GTX 10xx) to 1/64 (RTX) of their float32 rate, and particles are copied to the GPU each step, so
the gain is largest for many particles (about 1e5 and up) on large 2D meshes. Details:
[docs/GPU.md](docs/GPU.md).

## Usage

```bash
python -m picstudio gui                                   # graphical interface
python -m picstudio run examples/child_langmuir_1d.pic.json
python -m picstudio sweep examples/thermionic_diode_1d.pic.json
mpiexec -n 4 python -m picstudio run model.pic.json --mode mpi
python -m picstudio check model.pic.json                  # validate a model
python -m picstudio info                                  # versions, threads, MPI, GPU
python -m picstudio run model.pic.json --backend auto     # use an NVIDIA GPU if available

# Planar EM surface-impedance example (10 µm staircase mesh)
python -m picstudio check examples/spr_planar_copper_sibc_10um.pic.json
python -m picstudio run examples/spr_planar_copper_sibc_10um.pic.json --mode serial
```

### Surface-impedance walls (planar EM)

Choose **Surface impedance (SIBC)** for a domain boundary or geometry object and enter its
positive **Wall conductivity σ [S/m]**. Each wall may have a different conductivity; the
SPR example uses 5.8e7 S/m for copper. The wall remains a particle-absorbing conductor.
The field solver applies the tangential relation E = Z[H] × n on exposed staircased faces,
with n directed from the vacuum into the wall,
using a 40-pole causal approximation to the good-conductor response
Z(s) = sqrt(μ₀ s / σ). The approximation is within 1% of the analytic impedance at
100 and 200 GHz. No metal skin-depth cells are required.

This option currently requires **2D-ZY**, **electromagnetic**, **No voltage (PEC only)** conductor
mode, and **legacy explicit** particle coupling. The 10 µm SPR file is a runnable
starting point, not a validated gain or attenuation result. Check cold dispersion,
attenuation, wall loss, and mesh convergence before using beam predictions. The
good-conductor approximation also requires skin depth small relative to wall curvature
and thickness.

#### Wall treatment: stair-step or conformal

**Study / Solver > Wall treatment** (2D-ZY and 2D-RZ electromagnetic) chooses how objects meet the grid:

- **Stair-step** (default): every cell is metal or vacuum. Use it when the walls lie on grid lines.
- **Conformal** (experimental): the solver uses the true surface. Use it for curved, sloped or off-grid
  walls. Every shape (rectangle, polygon, circle, ellipse, annulus, expression) can be used. Field maps
  also end at the true surface.

What conformal does with each object material:

| Material | Fields (TM channel: in-plane E, out-of-plane B) | Particles |
|---|---|---|
| Conductor | cells are cut at the wall; no loss | stop at the true wall |
| Surface impedance (SIBC) | cut cells with the wall loss of the true surface; each object has its own conductivity | stop at the true wall |
| Dielectric | permittivity of a crossed cell averaged by volume and surface direction | stop at the true surface and leave their charge there |
| Absorber | none (vacuum) | stop at the true surface |
| Lossy, macroscopic | averaged permittivity, permeability and conductivity | pass through |
| Vacuum | cuts an opening into earlier objects | pass through |

Conductor voltages (not together with surface impedance), space-charge-limited, field, thermionic and prescribed emission, secondary electron emission,
wave sources, and periodic, symmetry (Neumann), reflecting and absorbing sides work with conformal walls.

The **Geometry** tab draws the walls that the solver uses in magenta, with the metal filled up to them.
**Show mesh** also shades the vacuum part of the cut cells in violet. **Check model** lists any
setting that the chosen treatment cannot run with, and reports the number of cut cells.

Limits:

- It runs on the CPU in one process (a GPU setting is ignored, with a note in the log), without smoothing.
- Run time is about 1.2 to 2 times that of stair-step walls in planar models, and more for space-charge-limited
  round emitters, in RZ, with periodic or symmetry sides and with magnetic or conducting media.
- The bias model *Floating*, the energy diagnostics and the work-centered coupling are not available.
- The TE channel (out-of-plane E) keeps the stair-step walls. In RZ, its walls are lossless.
- Macroscopic materials need 2D-ZY, as with stair-step walls.
- Frequency errors at sloped dielectric surfaces fall in proportion to the cell size; at metal walls they fall
  faster.
- The field at sharp metal corners is corrected (docs/THEORY.md section 5), but not where a dielectric touches the
  corner or where the metal is thinner than one cell.
- Cells with disconnected vacuum fragments are rejected, with the reason shown in the Geometry tab. Refine
  the mesh there.
- It needs Shapely 2.1 or later: `python -m pip install "shapely>=2.1"` (part of the `gui` and `conformal` extras).

Checks against exact solutions: `python benchmarks/bench_conformal.py` (results in
`benchmarks/results/conformal_general.json`). Comparison with WarpX: `benchmarks/warpx_conformal`.

Older files with `conformal_cavity`, `conformal_open` and `conformal_grating`, or with the `wall_treatment`
values `aligned`, `conformal cavity` and `conformal grating cavity`, still open and run the same way.

Run `python benchmarks/open_conformal_ends.py` to verify field absorption
and particle exit at both ends on a 10 µm grid. The opt-in mode supports
beam-on verification.

**SPR growth rate and start current against the mesh** (`python benchmarks/bench_spr_mesh.py`, results in
`benchmarks/results/spr_mesh.json`): 35 copper grooves, 50 keV beam. Growth rate of the wave at 1,000 A/m, in 1/ns:

| Cell size | Reentrant, conformal | Reentrant, stair-step | Straight grooves, conformal | Straight grooves, stair-step |
|---|---|---|---|---|
| 10 µm | 18.0 | 22.5 | 6.2 | 15.3 |
| 5 µm | 17.5 | 22.7 | 5.4 | 10.6 |
| 3.3 µm | 18.1 | 20.6 | 5.2 | 8.2 |
| 2.5 µm | | 19.2 | | 7.2 |

![SPR growth rate and start current against cell size](benchmarks/results/spr_mesh.png)

- With conformal walls the result hardly depends on the mesh, because the field at the sharp metal edges is corrected
  (docs/THEORY.md section 5). This also holds for straight grooves that lie on grid lines.
- With stair-step walls there is no such correction. The growth rate is still falling at 2.5 µm, and at 10 µm it is
  about 1.25 times (reentrant) and 2.5 to 3 times (straight) too high. Use conformal walls for gratings.
- Reentrant start current with conformal walls: 230, 245 and 240 A/m at 10, 5 and 3.3 µm, each ±30 to 40. Stair-step gives
  430 ± 130 at 10 µm and 170, 195 and 225 (±20) at 5, 3.3 and 2.5 µm.

With PEC metal, the reentrant grooves were also run in WarpX (`benchmarks/warpx_spr`). WarpX approaches the VEXPACE
result as its mesh is refined: its growth rate is 11 % higher at 10 µm and 4 % higher at 2.5 µm.

Before you publish a growth rate, start current or efficiency, repeat the run on a finer mesh. The numbers hold for this
geometry and beam only. Power after saturation, for 60 µm deep straight grooves, is compared with stair-step walls and
WarpX in [docs/CONFORMAL_WALLS.md](docs/CONFORMAL_WALLS.md), which also explains how conformal walls work.

For the 50 keV, 1,000 A/m copper SPR decks with a right-hand collector, run

```bash
python benchmarks/open_conformal_spr.py "path/to/model.pic.json" "path/to/output"
```

The benchmark uses 10 µm cells and advances through beam transit for 55 ps
with the deck's emitter and end conditions. It checks the injected current,
collector arrival, total charge balance, and local continuity on sampled
cut-cell trajectories, then writes `audit.json`. The input deck is unchanged.

From Python:

```python
from picstudio import load_model, Simulation

model = load_model("examples/child_langmuir_1d.pic.json")
model["parameters"]["V0"] = "2000"
sim = Simulation(model, out_dir="out")
sim.run()
history, columns = sim.history_array()
```

The Python package is named `picstudio`; model files use the extension `.pic.json`.

## Examples

All examples are in [`examples/`](examples) and under **File → Examples** in the interface.

| Example | Geometry, solver | Physics |
|---|---|---|
| `child_langmuir_1d`, `virtual_cathode_1d` | 1D ES | Child–Langmuir diode; over-injected beam and virtual cathode |
| `child_langmuir_periodic_zy`, `child_langmuir_strip_zy`, `child_langmuir_disk_rz` | ZY / RZ ES | 2D space-charge-limited flow [[9, 10]](#references) |
| `coaxial_diode_rz` | RZ ES | Langmuir–Blodgett radial flow [[11]](#references) |
| `thermionic_diode_1d`, `field_emission_1d` | 1D ES | emission laws with space charge |
| `yylau_2026_strip_caseA_zy`, `yylau_2026_strip_E3_zy`, `yylau_2026_disk_rz` (+ `_virtual_cathode` variants) | ZY / RZ ES, refined mesh | limiting current of small emitters [[4]](#references) |
| `local_mesh_confined_strip_zy`, `local_mesh_b0_envelope_zy` | ZY ES, manual local P1 triangles | rectangle/polygon refinement for confined and expanding beams |
| `plasma_oscillation_1d`, `landau_damping_1d` | 1D ES | Langmuir oscillation; Landau damping (kλ_D = 0.5) |
| `two_stream_1d`, `beam_plasma_1d`, `beam_plasma_zy` | 1D / ZY ES | streaming instabilities |
| `pierce_diode_1d` | 1D ES | Pierce diode instability [[12]](#references) |
| `beam_expansion_zy`, `beam_drift_tube_rz`, `beam_solenoid_rz` | ZY / RZ ES | space-charge beam expansion; Brillouin focusing |
| `dielectric_charging_zy` | ZY ES | beam charging of a dielectric |
| `two_cylinder_lens_rz` | RZ ES, field only | two-cylinder electrostatic lens [[2, 3]](#references) |
| `planar_magnetron_es` | ZY ES | crossed-field diode, Hull cutoff [[6]](#references) |
| `planar_magnetron_em`, `a6_magnetron_em` | ZY EM | planar vane magnetron [[6–8]](#references); A6 relativistic magnetron [[13, 14]](#references) |
| `relativistic_diode_rz_em` | RZ EM | TEM-port-driven coaxial diode |
| `laser_plasma_1d`, `laser_plasma_zy`, `laser_focus_zy`, `laser_wakefield_1d` | 1D / ZY EM | laser–plasma interaction and focusing |
| `beam_plasma_wakefield_1d`, `plasma_wakefield_rz` | 1D / RZ EM | beam-driven plasma wakefields |
| `gas_diode_mcc_1d`, `gas_diode_mcc_zy`, `gas_diode_mcc_rz` | 1D / ZY / RZ ES-MCC | argon-filled diode: elastic, excitation, ionization, ion charge exchange |
| `ccp_helium_turner_1d` | 1D ES-MCC | capacitive RF discharge in helium, Turner et al. (2013) benchmark case 1 |
| `crossed_field_gas_diode_mcc_1d` | 1D ES-MCC | magnetically insulated diode above the Hull field; collisions carry current across |
| `crossed_field_gas_diode_mcc_zy` | 2D-ZY ES-MCC | the same diode in 2D, periodic along the E x B drift (y), B out of the plane |
| `conformal_round_diode_zy`, `conformal_spherical_diode_rz` | ZY / RZ EM | space-charge-limited diodes with a round cathode, conformal walls |
| `conformal_beam_on_rod_zy` | ZY EM | electron slab onto a round rod, conformal walls; compared with WarpX |
| `conformal_dielectric_charging_zy` | ZY EM | a beam charges a round dielectric rod, conformal surface |

## Validation

`python benchmarks/run_all.py` runs the complete suite and writes
[`benchmarks/results/VALIDATION_REPORT.md`](benchmarks/results/VALIDATION_REPORT.md). Selected results:

| Benchmark | Result |
|---|---|
| Poisson solver, 1D / ZY / RZ | second-order convergence |
| Child–Langmuir law, 1 kV / 100 kV (relativistic) | +1.3 % / +1.5 % |
| 2D strip emitter vs Lau [[10]](#references), W/d = 1–4 | +0.2 … +1.9 % |
| Langmuir–Blodgett coaxial flow [[11]](#references) | +0.6 % |
| Two-cylinder lens, axial potential / peak field [[2, 3]](#references) | 3×10⁻⁴ V₂ / −0.19 % |
| Landau damping, kλ_D = 0.5 (exact Vlasov root) | γ +3.5 %, ω −0.04 % |
| Two-stream / beam–plasma growth rates | −0.25 % / −0.3 % |
| Pierce diode instability [[12]](#references), α = 1.5π / 2.5π | γ −2.1 % / −5.4 % |
| Cavity eigenmodes (TM, TE, RZ) | −0.02 % |
| Electromagnetic charge conservation | 10⁻¹⁵ |
| Limiting current of small emitters vs POISSON [[4]](#references) | +0.06 … +0.24 % |
| Code-to-code with WarpX [[15]](#references): two-stream, Pierce diode, RZ beam, EM wake | 0.04 %, 0.05 %, 1.4 %, 0.06 % |
| Particle pushers vs WarpX (Boris, Vay, Higuera–Cary) | 10⁻⁸ … 10⁻¹⁵ |
| Crossed-field gaps vs WarpX, planar / coaxial | potential ≤ 1.2·10⁻⁴ V₀ / 10⁻⁶ V₀ |
| A6 magnetron at 360 kV, 0.8 T (measured ≈ 2.3 GHz [[13, 14]](#references)) | π mode at 2.10 GHz, −8.7 % |
| Secondary emission yields (3 channels, 0°–70°) vs EDIPIC | yield functions to 10⁻⁷; PIC channels within 0.8 %, totals within 0.1 % |
| Two-surface multipactor growth vs Hatch–Williams / Vaughan theory | −0.09 % / +0.01 % at 120 / 200 V |
| Secondary-emitting plasma sheath vs EDIPIC, γ = 0 … 0.9 (8 to 20 runs each) | potentials within 1.1 %, ion flux within 1.1 %, electron flux within 1.7 % |
| Two-plate multipactor growth vs EDIPIC, 80–300 V | growth factor per RF period within 2.0 % (0.6 % at a 0.25 ps step) |
| Coaxial multipactor vs Iqbal et al. 2026 Fig. 2 (PEC and ε_r = 4.6) | lower threshold within 1.4 % of the paper's sheet model, dielectric factor 1 + 1/ε_r within 1.2 %, 39 of 40 chart columns on the paper's threshold within one grid step |

## References

1. T. Gustafsson and G. D. McBain, "scikit-fem: A Python package for finite element assembly,"
   J. Open Source Softw. **5**, 2369 (2020). [doi:10.21105/joss.02369](https://doi.org/10.21105/joss.02369)
2. L. S. Goddard, "Optical characteristics of a two-cylinder electrostatic lens," Math. Proc. Camb. Phil. Soc.
   **42**, 106 (1946). [doi:10.1017/S0305004100022829](https://doi.org/10.1017/S0305004100022829)
3. R. D. Cook and D. W. O. Heddle, "The simple accurate calculation of cylinder lens potentials and focal
   properties," J. Phys. E: Sci. Instrum. **9**, 279 (1976). [doi:10.1088/0022-3735/9/4/012](https://doi.org/10.1088/0022-3735/9/4/012)
4. Y. Y. Lau, D. P. Chernin, Y. Heri and P. Zhang, "Solution to an unsolved problem in diodes: Limiting current for
   small emission area and low emission energy," arXiv:2607.24590 (2026). [doi:10.48550/arXiv.2607.24590](https://doi.org/10.48550/arXiv.2607.24590)
5. J. P. Verboncoeur, A. B. Langdon and N. T. Gladd, "An object-oriented electromagnetic PIC code,"
   Comput. Phys. Commun. **87**, 199 (1995). [doi:10.1016/0010-4655(94)00173-Y](https://doi.org/10.1016/0010-4655%2894%2900173-Y)
6. Y. Y. Lau, J. W. Luginsland, K. L. Cartwright, D. H. Simon, W. Tang, B. W. Hoff and R. M. Gilgenbach,
   "A re-examination of the Buneman–Hartree condition in a cylindrical smooth-bore relativistic magnetron,"
   Phys. Plasmas **17**, 033102 (2010). [doi:10.1063/1.3328804](https://doi.org/10.1063/1.3328804)
7. R. V. Lovelace and E. Ott, "Theory of magnetic insulation," Phys. Fluids **17**, 1263 (1974).
   [doi:10.1063/1.1694876](https://doi.org/10.1063/1.1694876)
8. M. A. Franzi, R. M. Gilgenbach, B. W. Hoff, D. A. Chalenski, D. Simon, Y. Y. Lau and J. Luginsland,
   "Recirculating-planar-magnetron simulations and experiment," IEEE Trans. Plasma Sci. **41**, 639 (2013).
   [doi:10.1109/TPS.2013.2242493](https://doi.org/10.1109/TPS.2013.2242493)
9. J. W. Luginsland, Y. Y. Lau and R. M. Gilgenbach, "Two-dimensional Child–Langmuir law,"
   Phys. Rev. Lett. **77**, 4668 (1996). [doi:10.1103/PhysRevLett.77.4668](https://doi.org/10.1103/PhysRevLett.77.4668)
10. Y. Y. Lau, "Simple theory for the two-dimensional Child–Langmuir law," Phys. Rev. Lett. **87**, 278301 (2001).
    [doi:10.1103/PhysRevLett.87.278301](https://doi.org/10.1103/PhysRevLett.87.278301)
11. I. Langmuir and K. B. Blodgett, "Currents limited by space charge between coaxial cylinders,"
    Phys. Rev. **22**, 347 (1923). [doi:10.1103/PhysRev.22.347](https://doi.org/10.1103/PhysRev.22.347)
12. J. R. Pierce, "Limiting stable current in electron beams in the presence of ions," J. Appl. Phys. **15**, 721
    (1944). [doi:10.1063/1.1707378](https://doi.org/10.1063/1.1707378)
13. G. Bekefi and T. J. Orzechowski, "Giant microwave bursts emitted from a field-emission, relativistic-electron-beam
    magnetron," Phys. Rev. Lett. **37**, 379 (1976). [doi:10.1103/PhysRevLett.37.379](https://doi.org/10.1103/PhysRevLett.37.379)
14. A. Palevsky and G. Bekefi, "Microwave emission from pulsed, relativistic e-beam diodes. II. The
    multiresonator magnetron," Phys. Fluids **22**, 986 (1979). [doi:10.1063/1.862663](https://doi.org/10.1063/1.862663)
15. L. Fedeli, A. Huebl, F. Boillod-Cerneux, T. Clark, K. Gott, C. Hillairet, S. Jaure, A. Leblanc, R. Lehe, A. Myers,
    C. Piechurski, M. Sato, N. Zaim, W. Zhang, J.-L. Vay and H. Vincenti, "Pushing the frontier in the design of
    laser-based electron accelerators with groundbreaking mesh-refined particle-in-cell simulations on
    exascale-class supercomputers," in *SC22: International Conference for High Performance Computing,
    Networking, Storage and Analysis* (IEEE, 2022), pp. 1–12. [doi:10.1109/SC41404.2022.00008](https://doi.org/10.1109/SC41404.2022.00008)
    WarpX source code: [github.com/BLAST-WarpX/warpx](https://github.com/BLAST-WarpX/warpx).
16. J. P. Boris, "Relativistic plasma simulation: optimization of a hybrid code," in *Proc. Fourth Conference on
    Numerical Simulation of Plasmas* (Naval Research Laboratory, Washington, D.C., 1970), pp. 3–67.
17. J.-L. Vay, "Simulation of beams or plasmas crossing at relativistic velocity," Phys. Plasmas **15**, 056701
    (2008). [doi:10.1063/1.2837054](https://doi.org/10.1063/1.2837054)
18. A. V. Higuera and J. R. Cary, "Structure-preserving second-order integration of relativistic charged particle
    trajectories in electromagnetic fields," Phys. Plasmas **24**, 052104 (2017).
    [doi:10.1063/1.4979989](https://doi.org/10.1063/1.4979989)
19. T. Zh. Esirkepov, "Exact charge conservation scheme for particle-in-cell simulation with an arbitrary
    form-factor," Comput. Phys. Commun. **135**, 144 (2001).
    [doi:10.1016/S0010-4655(00)00228-9](https://doi.org/10.1016/S0010-4655%2800%2900228-9)
20. C. K. Birdsall and A. B. Langdon, *Plasma Physics via Computer Simulation* (McGraw-Hill, New York, 1985).

## Documentation

- [User guide](docs/USER_GUIDE.md): building, running and post-processing a model.
- [Methods list](docs/METHODS.md): everything the code can do, where it is in the code, and what differs from WarpX and EDIPIC. **Start here if you want to extend the code.**
- [Numerical methods](docs/THEORY.md): mesh, solvers, emission, particle push, parallelisation.
- [Comparison with other codes](docs/COMPARISON.md): feature overview and algorithm-by-algorithm comparison with WarpX, results against WarpX and EDIPIC.
- [Manual local mesh refinement](docs/LOCAL_MESH.md): rectangle/polygon settings and fixed P1 mesh.
- [Local mesh verification](docs/LOCAL_MESH_VERIFICATION.md): stationary Lau comparisons, PIC behavior checks and unit tests.
- [PIC-MCC](docs/MCC.md): the `electrostatic_mcc` solver, gas data, settings, benchmarks.
- [Secondary electron emission](docs/SEE.md): yield models, settings, EDIPIC and multipactor benchmarks.
- [GPU backend](docs/GPU.md): opt-in NVIDIA GPU runs, installation per GPU generation, CPU/GPU agreement.
- [Validation report](benchmarks/results/VALIDATION_REPORT.md); [PIC-MCC benchmark report](benchmarks/results/mcc/MCC_REPORT.md).

## Repository layout

```
picstudio/      Python package: model schema, mesh, field solvers, particles, emission, GUI
examples/       ready-to-run models and their generator (make_examples.py)
benchmarks/     validation suite, WarpX comparison scripts and results
docs/           user guide, numerical methods, code comparison, figures
tests/          unit tests (pytest)
install/        installers and launchers
```


**Intended use:** VEXPACE is provided for personal research, education, and internal evaluation. Redistribution of the original VEXPACE contributions covered by the current license requires prior written permission. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Author

**Md Arifuzzaman Faisal**  
Website: [www.arifuzzaman.info](https://www.arifuzzaman.info/)

## License

Copyright © 2026 Md Arifuzzaman Faisal. The author's original VEXPACE contributions are offered under the [Personal and Internal Use License](LICENSE). Redistribution under that license requires prior written permission.

Third-party data and components (among them the Ar and He cross-section tables of the WarpX project) keep their own licenses: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

VEXPACE is an independently maintained research project and is not affiliated with or endorsed by the WarpX team or its institutions.
