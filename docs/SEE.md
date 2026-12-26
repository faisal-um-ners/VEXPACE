# Secondary electron emission (SEE)

Electrons and ions that strike a wall can release secondary electrons. VEXPACE models this on every
surface that absorbs particles: the four domain sides (with **Particle boundary = absorb**) and objects
made of conductor, surface-impedance, dielectric or absorber material. Switch on **Secondary electron
emission** in the side's or the object's settings; each surface has its own yield model and parameters.
It works in 1D-Z, 2D-ZY and 2D-RZ, with the `electrostatic`, `electrostatic_mcc` and (legacy-coupled)
`electromagnetic` solvers, on uniform, graded and local triangular meshes. It is off by default, and runs
without it are unchanged bit for bit (the random-number stream is not touched).

The model follows the bounded-plasma code EDIPIC (D. Sydorenko, PhD thesis, University of Saskatchewan,
2006; [github.com/PrincetonUniversity/EDIPIC](https://github.com/PrincetonUniversity/EDIPIC)); VEXPACE's
implementation is its own.

## Electron-induced emission: three channels

An electron of energy E striking the surface at angle θ from the normal is

| Channel | Coefficient | What leaves the wall |
|---|---|---|
| elastic reflection | r_e(E, θ) | the electron with its energy; specular or diffuse (*Elastic reflection*) |
| inelastic backscattering | r_i(E, θ) | the electron with an energy uniform between 0 and E |
| true secondaries | δ(E, θ) | new electrons with a thermal spectrum of temperature T |

**Vaughan model** (*Electron-induced yield model = Vaughan*), energies in eV:

    E_max(θ) = E_max (1 + k_s θ²/π),    δ_max(θ) = δ_max (1 + k_s θ²/2π)
    v        = (E − E_0) / (E_max(θ) − E_0)
    δ_V      = δ_max(θ) (v e^(1−v))^k,   k = 0.62 (v < 1), 0.25 (v ≥ 1);   0 for E ≤ E_0

(J. R. M. Vaughan, IEEE Trans. Electron Devices 36, 1963, 1989), split as in EDIPIC:

    r_e = elastic peak(E) + f_e,high δ_V,    r_i = f_i δ_V,    δ = (1 − f_e,high − f_i) δ_V

The elastic peak rises linearly from its threshold, reaches its peak coefficient at the peak energy and
then decays over the half-width. Defaults: δ_max = 2.0 at E_max = 300 eV, E_0 = 12.5 eV, k_s = 1
(dull surface; 0 rough, 2 polished), elastic 2 / 10 eV / 0.55 / 14 eV / f_e,high = 0.03, inelastic
f_i = 0.07, T = 2 eV. Set the elastic peak and the fractions to 0 for true secondaries only.

**Vaughan 1993 model** (*Vaughan 1993 (revised, true secondaries only)*): the revised formula
(J. R. M. Vaughan, IEEE Trans. Electron Devices 40, 830, 1993) as used in coaxial multipactor studies
(A. Iqbal, M. Mashrafi and P. Zhang, Phys. Plasmas 33, 123508, 2026), with E_0 the threshold energy:

    E_max(θ) = E_max (1 + k_s θ²/2π),   δ_max(θ) = δ_max (1 + k_s θ²/2π),   w = (E − E_0) / (E_max(θ) − E_0)
    δ = δ_max(θ) (w e^(1−w))^0.56  (0 < w < 1),   δ_max(θ) (w e^(1−w))^0.25  (1 ≤ w < 3.6),   1.125 δ_max(θ) w^−0.35  (w ≥ 3.6)

All of it is true secondaries (no elastic or inelastic channel).

**Constant model**: fixed coefficients for elastic, inelastic and true emission between E_min and E_max.

**Sampling.** Each incident macro-particle is treated on its own, and every particle it produces keeps
its weight. A random number picks elastic or inelastic return; otherwise true secondaries are emitted with
probability δ when the total yield r_e + r_i + δ ≤ 1, and when it exceeds 1 the remaining fraction emits
δ / (1 − r_e − r_i) electrons on average (its integer part plus one more with the probability of the
fractional part). The mean yields equal the coefficients exactly.

**Weighted sampling** (*Secondary sampling = Weighted*): each incident macro-particle returns exactly one
macro-particle, of a channel picked with probability proportional to its coefficient, with its weight
multiplied by the total yield (zero yield: the particle is absorbed). The particle number stays constant
while the physical number of electrons, the summed weight, grows or decays: the weighted-sheet method of
multipactor Monte Carlo models, useful when a discharge grows by orders of magnitude. The mean yields are
again exact. The default, *Split*, is the integer sampling above.

## Ion-induced emission

Every positive species striking the surface with energy ≥ *minimum ion energy* releases on average
γ electrons (*Ion-induced yield gamma*, 0 = off; γ > 1 is allowed) with temperature *Ion-induced:
electron temperature*.

## Emission law

| *Emission law* | Direction | True-secondary energy |
|---|---|---|
| Lambertian, flux-Maxwellian (default) | cosine law per solid angle, sin θ = √R | E e^(−E/T): a half-Maxwellian emitted at T, ⟨E⟩ = 2T |
| EDIPIC (all geometries) | sin θ = R | √E e^(−E/T), ⟨E⟩ = 1.5T (for code-to-code comparisons with EDIPIC) |
| Normal, single energy T | along the normal | exactly T (cold emission of multipactor theory) |
| Planar cosine, E·exp(−E/T) | angle density cos θ in the plane of the normal and the out-of-plane direction (in RZ the azimuthal one), i.e. sin θ uniform in [−1, 1] | E e^(−E/T), ⟨E⟩ = 2T (the coaxial multi-sheet model of Iqbal et al. 2026, with T = E0m) |

Diffuse elastic and inelastic electrons use the same angular law.

## Where secondaries are born

The secondary starts at the impact point on the surface. For the domain sides this is where the
particle's last step crossed the wall; for objects it is found by bisection along the step against the
same cells (or triangles of a local mesh) that absorb particles, and the outward normal is that of the
crossed cell face (local mesh: from the shape around the impact point). Each secondary then flies in the
local field for a random fraction of the time step, so births spread over the step instead of all starting on
the wall at the same instant. Its velocity is stored half a step behind its position, as for every other
particle of the leapfrog scheme. In electromagnetic runs its current is deposited from the wall point, so charge
conservation (Gauss's law) holds exactly.

Secondaries go to the electron species named in *Secondary species* (default: the first electron species).
Secondaries may also be put in a species of their own, e.g. to see them separately in the results.

## Currents, charge and output

- `I_<surface>` is the net current to the surface: the absorbed particles minus the electrons that
  leave it. `Isee_<surface>` (new history column, one for each emitting surface) is the current carried by
  the emitted electrons alone (negative: electrons leaving).
- A charged dielectric (*Accumulate surface charge*, electrostatic runs) keeps only the net charge: the
  charge of each secondary is taken off its surface.
- The energy diagnostics count secondaries as inserted energy.

Limits: not available with the work-centered EM coupling (an error says so). Secondaries do not cause
further emission in the step they are born (they can on their next impact).

## Validation

Six benchmarks (`python benchmarks/run_all.py see_yields see_ion see_multipactor see_sheath see_coax see_multipactor_edipic`,
about 40 minutes on 4 cores, plus a few hours for the coaxial charts; results in
[benchmarks/results/VALIDATION_REPORT.md](../benchmarks/results/VALIDATION_REPORT.md)). Each is also an
example project (below).

| # | Benchmark | Reference | Result |
|---|---|---|---|
| 35 | PIC beams of 10⁶ electrons at 10 energies (5 eV–2 keV) and 0°, 45°, 70° | EDIPIC's own yield functions (tabulated by EDIPIC 1D every 1 eV); exact moments of the emission laws | yield functions to 10⁻⁷; PIC channels within 0.8 %, totals within 0.1 % |
| 36 | ion beam on a wall with γ = 0.35 above 100 eV | current balance I_wall = I_ion (1 + γ) | within 0.7 % |
| 37 | two-surface multipactor, 1.5 mm gap at 1 GHz | Hatch–Williams / Vaughan resonance theory: growth δ(E_i)² per RF period | −0.09 % / +0.01 % at 120 / 200 V; no growth where theory has no stable resonance |
| 38 | collisionless H plasma slab with a secondary-emitting wall, γ = 0, 0.5, 0.75, 0.9 | EDIPIC 1D on the same problem, 8 runs (random seeds) in each code, 20 at γ = 0.75; Hobbs–Wesson critical yield (virtual cathode above γ_c = 0.81) | potentials within 1.1 %, ion flux within 1.1 %, electron flux within 1.7 % |
| 39 | coaxial multipactor, 2–3 mm vacuum annulus, PEC and with an ε_r = 4.6 dielectric annulus | Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508 (2026), Fig. 2(a,b); an independent implementation of their sheet model; the dielectric threshold factor 1 + 1/ε_r | lower threshold within 1.4 % of the paper's sheet model, dielectric factor 1 + 1/ε_r within 1.2 %, 39 of 40 chart columns on the paper's threshold within one grid step |
| 40 | the plates of benchmark 37 with EDIPIC's emission law, 80–300 V, true secondaries only and all three emission types | EDIPIC 1D on the same problem, 4 runs in each code; electron number growth factor per RF period | within 2.0 % at a 1 ps step, 0.6 % at 0.25 ps; dies out in both codes at 80 and 300 V |

**Why ensembles for the sheath.** The slab of benchmark 38 decays and carries ion-acoustic fluctuations:
one run of either code scatters by 2–4 % in the sheath potential and 1–2 % in the wall fluxes from one
random seed to the next. A single-run comparison therefore cannot be tighter than a few per cent; the
benchmark compares the means of 8 runs per code, and of 20 at γ = 0.75. The potential near the wall, which itself goes to zero
(and below zero above γ_c), is compared as a fraction of the plasma-to-wall potential drop.

The electron flux needs the most runs. At a steady floating wall it is Γ_i / (1 − γ), so at γ = 0.75 a small
change of the emission ratio changes it four times as much. With 20 runs per code it is 1.6 % ± 0.6 % below
EDIPIC's. Part of that is EDIPIC's time step: against 7 EDIPIC runs with a three times smaller step the
difference is 0.5 % ± 0.6 %. The codes differ in where a secondary's charge goes in its first step (EDIPIC
puts the electron on the wall node, VEXPACE flies it for a random fraction of the step into the first cell).

**Two-plate multipactor against EDIPIC (40).** The growth factor per RF period is compared, not the electron
number, because a small difference per period adds up over the periods. At 200 V EDIPIC's growth factor drops
by about 1 % when its step goes from 1 to 0.25 ps, while VEXPACE's changes by 0.2 %; the two codes approach
each other as the step gets smaller. EDIPIC has no RF voltage as an input; the small change that adds it is
described with the reference data.

**Coaxial multipactor (39).** The paper computes susceptibility charts with a multi-sheet Monte Carlo
model: electron sheets in the quasi-static coaxial field V0 sin(ωt) / (r (D_v + D_d/ε_r)), with the revised
Vaughan yield (E_max0 = 250 eV, δ_max0 = 2.5, E_th = 19.34 eV, k_s = 1), the planar cosine emission law
(E0m = 2 eV) and weighted sheets; a point is susceptible when the growth per RF period over periods 1–10
exceeds 1. VEXPACE runs the same line as a 2D-RZ electrostatic PIC model with these settings (the dielectric
as a dielectric object without surface charging, as in the paper's Fig. 2). Its charts are compared with
the paper's lower threshold read from the figure (`benchmarks/iqbal2026/digitize_fig2.py`, good to one
grid step, 10 %); for a per-cent check the lower threshold at five f·d values is compared with an
independent implementation of the paper's model (`benchmarks/iqbal2026/sheet_model.py`) with the same
seeding. That implementation keeps the angular-momentum (centrifugal) term that the paper's Eq. 8 drops;
a PIC code in RZ has it. With the same vacuum gap the dielectric raises the voltage threshold by exactly
1 + 1/ε_r at the paper's Λ = 1, which tests VEXPACE's field solve with the dielectric.

The EDIPIC reference data are in `benchmarks/edipic_compare/reference/`; to regenerate them with your own
EDIPIC build see [benchmarks/edipic_compare/README.md](../benchmarks/edipic_compare/README.md).

## Examples

Made by `examples/make_see_examples.py`, one for each benchmark:

| Example | What it shows |
|---|---|
| `see_yield_beam_1d.pic.json` | 300 eV electrons on a Vaughan wall at 45°: elastic, inelastic and true secondaries (35) |
| `see_ion_induced_1d.pic.json` | a 500 eV H+ beam releasing γ = 0.35 electrons per ion (36) |
| `see_multipactor_120V_1d.pic.json` | two-surface multipactor at the 80 eV first-order resonance, growth 1.72 per period (37) |
| `multipactor_parallel_plates_1d.pic.json` | the same at 200 V: 156 eV impacts, growth about 3 per period (37) |
| `see_sheath_virtual_cathode_1d.pic.json` | plasma sheath with γ = 0.9 emission and a virtual cathode, the EDIPIC problem (38) |
| `see_coax_multipactor_pec_rz.pic.json` | coaxial multipactor, PEC line, f·d = 3 GHz mm (39, Iqbal et al. Fig. 2a) |
| `see_coax_multipactor_dielectric_rz.pic.json` | the same with the ε_r = 4.6 dielectric annulus (39, Fig. 2b) |
| `see_multipactor_edipic_1d.pic.json` | two-surface multipactor at 200 V with all three emission types, the EDIPIC problem (40) |
