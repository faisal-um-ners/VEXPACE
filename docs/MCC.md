# PIC-MCC: electrostatic PIC with Monte Carlo collisions

Select **Study / Solver › Field solver = `electrostatic_mcc`**. The field solve, particle push,
emission, boundaries and diagnostics are exactly those of the `electrostatic` solver in 1D-Z, 2D-ZY
and 2D-RZ; after every push the electrons and ions also collide with a uniform neutral background gas.
With `electrostatic` (or `electromagnetic`) selected nothing in this document runs and the results are
bit-for-bit those of earlier versions.

## How PIC-MCC works

A gas at pressure p and temperature T has the density n_g = p / (k_B T). It is not simulated with
particles: it is a fixed background that the charged macro-particles scatter on. Each time step:

1. **PIC part (unchanged).** Deposit charge, solve Poisson's equation (finite elements), gather E,
   push the particles (Boris), apply wall boundaries, emit.
2. **Collision test.** A particle with kinetic energy ε and speed v collides during dt with
   probability P = 1 − exp(−n_g σ_T(ε) v dt), where σ_T is the sum of the cross sections of all
   enabled processes.
3. **Null-collision selection (speed-up, exact).** Instead of evaluating P for every particle, a
   bound ν_max ≥ n_g σ_T v over the current energy range gives P_max = 1 − exp(−ν_max dt); a random
   subset of the particles (binomial(N, P_max) of them) are candidates, and each candidate collides
   with probability P / P_max. Every particle therefore still collides with exactly P, but only a few
   per cent of the particles are touched per step. ν_max is rebuilt every step from the largest
   particle energy, so it adapts to the run.
4. **Choose the process** in proportion to the cross sections at ε and **scatter**:

| Process | What happens |
|---|---|
| e elastic | isotropic in the centre-of-mass frame of an atom at rest: v' = μ v + (1 − μ) \|v\| Ω, μ = m/(m+M). Mean energy loss 2mM/(m+M)² per collision |
| e excitation (each channel) | energy loss of the channel, new direction isotropic |
| e ionization | E_iz lost, the rest shared equally by the scattered and the new electron, both isotropic; a new ion with the gas temperature is born at the same point; both new particles get the parent's weight |
| ion isotropic | against a neutral drawn from the gas Maxwellian, isotropic in the centre-of-mass frame |
| ion backscatter | reversal of the relative velocity in the centre-of-mass frame; for the parent ion (Ar+ in Ar) this is resonant charge exchange: the ion leaves with the neutral's velocity |

For ions the collision probability uses the relative speed g to the sampled neutral and the
centre-of-mass energy ½ μ g². The scattering is done in the local orthonormal velocity frame
((z, x, y) in 1D-Z, (z, y, x) in 2D-ZY, (z, r, θ) in 2D-RZ), so the same code serves all three
geometries. With the relativistic pusher, energies and speeds use u = γv consistently.

These are the rules of WarpX's background MCC module and of the 1D code `pic1d.py` that was used for
the crossed-field gas-diode study; the Ar tables are WarpX's.

## Settings (Study / Solver, shown for `electrostatic_mcc`)

| Setting | Meaning |
|---|---|
| MCC: background gas | every installed gas: built-in Ar, He, Ne, N2 and the folders in `~/.vexpace/gases/` or `$VEXPACE_GAS_PATH` (see `picstudio/mcc/gases/README.md`, "Adding a gas"); or custom |
| MCC: custom gas folder | folder with `gas.json` and the tables (relative to the project file) |
| MCC: gas pressure, unit | p in mTorr, Torr, Pa or mbar |
| MCC: gas temperature | T in K (neutral density and the ions' thermal partners) |
| MCC: electron species | the species that collides as electrons |
| MCC: ion species | receives the ions born by ionization and has ion-neutral collisions. Use the gas ion (preset Ar+ for argon; a custom species with the gas mass for Ne+, N2+) |
| MCC: process switches | elastic, excitation, ionization, ion isotropic, ion backscatter |
| MCC: random seed | separate random stream for the collisions |

The run log prints the gas density and the largest electron collision frequency ν with ν·dt; keep
ν·dt ≲ 0.05 (the log warns above P = 0.1 per step). With an automatic time step VEXPACE chooses dt
from the field, plasma and cyclotron limits only, so check this line for dense gases. At the end of a
run `mcc_summary.json` lists the number of collisions of each kind (macro and real), the ionization
births and the energy lost to the gas.

## Limits

- Electrostatic only (the `electromagnetic` solver has no collisions).
- One gas, uniform density and temperature; neutrals are not depleted or heated.
- No secondary electron emission from ion impact, no ion-impact ionization, no attachment,
  no Coulomb collisions.
- Species with motion `z_only` / `y_only` scatter in 3V, but the push then removes the transverse
  velocity again.
- Ion-neutral tables are used up to their last point and held constant beyond.

## Examples

`examples/gas_diode_mcc_1d.pic.json`, `gas_diode_mcc_zy.pic.json`, `gas_diode_mcc_rz.pic.json`
(argon-filled diode, 300 V across 5 mm, 200 mTorr) `crossed_field_gas_diode_mcc_1d.pic.json`
(magnetically insulated diode at 1.2 B_H in 100 mTorr argon) with its 2D version
`crossed_field_gas_diode_mcc_zy.pic.json` (periodic along the E x B drift direction y, B along x), and `ccp_helium_turner_1d.pic.json`
(the 1D capacitive RF discharge in helium of the Turner et al. 2013 benchmark, case 1). They are generated by
`examples/make_mcc_examples.py`.

## Benchmarks

`benchmarks/bench_mcc.py` writes `benchmarks/results/mcc/MCC_REPORT.md`; see the summary in the
README. `benchmarks/bench_mcc_ccp.py` runs the full Turner et al. (2013) helium CCP case 1 (1280 RF
cycles) and compares the time-averaged ion density with the benchmark profile.
