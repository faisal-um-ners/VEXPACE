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

**Constant model**: fixed coefficients for elastic, inelastic and true emission between E_min and E_max.

**Sampling.** Each incident macro-particle is treated on its own, and every particle it produces keeps
its weight. A random number picks elastic or inelastic return; otherwise true secondaries are emitted with
probability δ when the total yield r_e + r_i + δ ≤ 1, and when it exceeds 1 the remaining fraction emits
δ / (1 − r_e − r_i) electrons on average (its integer part plus one more with the probability of the
fractional part). The mean yields equal the coefficients exactly.

## Ion-induced emission

Every positive species striking the surface with energy ≥ *minimum ion energy* releases on average
γ electrons (*Ion-induced yield gamma*, 0 = off; γ > 1 is allowed) with temperature *Ion-induced:
electron temperature*.

## Emission law

| *Emission law* | Direction | True-secondary energy |
|---|---|---|
| Lambertian, flux-Maxwellian (default) | cosine law per solid angle, sin θ = √R | E e^(−E/T): a half-Maxwellian emitted at T, ⟨E⟩ = 2T |
| EDIPIC 1D | sin θ = R | √E e^(−E/T), ⟨E⟩ = 1.5T (for code-to-code comparisons with EDIPIC) |
| Normal, single energy T | along the normal | exactly T (cold emission of multipactor theory) |

Diffuse elastic and inelastic electrons use the same angular law.

## Where secondaries are born

The secondary starts at the impact point on the surface. For the domain sides this is where the
particle's last step crossed the wall; for objects it is found by bisection along the step against the
same cells (or triangles of a local mesh) that absorb particles, and the outward normal is that of the
crossed cell face (local mesh: from the shape around the impact point). Each secondary then flies freely
for a random fraction of the time step, so births spread over the step instead of all starting on the wall
at the same instant. In electromagnetic runs its current is deposited from the wall point, so charge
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

Four benchmarks (`python benchmarks/run_all.py see_yields see_ion see_multipactor see_sheath`, about
5 minutes; results in [benchmarks/results/VALIDATION_REPORT.md](../benchmarks/results/VALIDATION_REPORT.md)):

| # | Benchmark | Reference | Result |
|---|---|---|---|
| 35 | PIC beams of 20 000 electrons at 10 energies (5 eV–2 keV) and 0°, 45°, 70° | EDIPIC's own yield functions (tabulated by EDIPIC 1D); exact moments of the emission laws | every channel within 0.016 (absolute), totals within 1 % |
| 36 | ion beam on a wall with γ = 0.35 above 100 eV | current balance I_wall = I_ion (1 + γ) | within 0.7 % |
| 37 | two-surface multipactor, 1.5 mm gap at 1 GHz | Hatch–Williams / Vaughan resonance theory: growth δ(E_i)² per RF period | within 2.2 %; no growth where theory has no stable resonance |
| 38 | collisionless H plasma slab with a secondary-emitting wall, γ = 0, 0.5, 0.75, 0.9 | EDIPIC 1D on the same problem; Hobbs–Wesson critical yield (virtual cathode above γ_c = 0.81) | potentials and wall fluxes within about 6 % |

The EDIPIC reference data are in `benchmarks/edipic_compare/reference/`; to regenerate them with your own
EDIPIC build see [benchmarks/edipic_compare/README.md](../benchmarks/edipic_compare/README.md).

## Example

`examples/multipactor_parallel_plates_1d.pic.json`: two plates 1.5 mm apart, one driven at 1 GHz with
200 V, both with Vaughan emission. Electrons lock onto the first-order resonance (impact energy about
156 eV) and their number grows about threefold each RF period; at 80 V the discharge dies.
