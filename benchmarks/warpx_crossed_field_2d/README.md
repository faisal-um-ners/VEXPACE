# 2D crossed-field diode: VEXPACE vs WarpX

A magnetically insulated planar diode run with the same setup in VEXPACE (2D-ZY) and in WarpX
(electrostatic, 2D Cartesian, PICMI), in vacuum and with an argon background (MCC). Nothing is shared between the two codes except the
physical setup.

## Setup

| Quantity | Value |
|---|---|
| Gap d, applied voltage V | 1 mm, 100 V |
| Magnetic field | B = 1.2 B_H, B_H = sqrt(2 m e V) / (e d) = 0.0337 T, perpendicular to E and to the periodic direction |
| Periodic length (E x B direction) | 0.5 mm |
| Grid | 200 (gap) x 100 (periodic) cells |
| Cathode emission | J = 10²¹ e A/m², 0.1 eV Maxwellian flux (Rayleigh normal speed, thermal transverse), 1600 macro-electrons per step |
| Time step, run length | 2 ps, 100 ns (50 000 steps) |
| Gas | vacuum case: none. Gas case: Ar at 100 mTorr, 300 K (see below) |

VEXPACE solves Poisson with P1 finite elements and uses Boris leapfrog with the emitter's own
birth-time sub-step. WarpX solves Poisson with MLMG finite differences and injects particles from Python
at the start of each step.

## Files

- `vexpace_crossed_field_2d.pic.json`: VEXPACE model, vacuum (`electrostatic`).
  Run: `python -m picstudio run vexpace_crossed_field_2d.pic.json --out vexpace_out`
- `vexpace_crossed_field_2d_gas.pic.json`: VEXPACE model, Ar 100 mTorr (`electrostatic_mcc`).
- `warpx_crossed_field_2d.py`: WarpX PICMI script (needs `pywarpx`); writes `warpx_zy.npz`.
  Run: `python warpx_crossed_field_2d.py` (vacuum) or
  `python warpx_crossed_field_2d.py '{"p_mTorr": 100, "t_end": 40e-9, "out": "warpx_zy_gas.npz"}'` (gas; same
  cross-section tables as VEXPACE, from `picstudio/mcc/gases/Ar`).
- `compare.py`: vacuum figures and `results/compare.json`.
  Run: `python compare.py vexpace_out warpx_zy.npz results`
- `compare_gas.py`: gas-case figures and `results_gas/compare_gas.json`.
  Run: `python compare_gas.py vexpace_gas_out warpx_zy_gas.npz results_gas`

## Results: vacuum

VEXPACE live monitor at 10 ns (E_y, z–v_z phase space, particles, electrode currents):

![VEXPACE live monitor at 10 ns](../../docs/images/gui_crossed_field_live.png)

Currents are normalized by the emitted current (80.1 mA/m). "Cathode return" is the fraction of emitted
current that comes back to the cathode; no electron reaches the anode in either code (B > B_H).

| Window | Cathode return, VEXPACE | Cathode return, WarpX | Macro-electrons, VEXPACE | Macro-electrons, WarpX |
|---|---|---|---|---|
| 0-10 ns | 0.789 | 0.792 | 0.920 M | 0.948 M |
| 10-30 ns | 0.811 | 0.814 | 3.16 M | 3.18 M |
| 30-60 ns | 0.966 | 0.966 | 5.17 M | 5.17 M |
| 60-100 ns | 0.996 | 0.997 | 5.37 M | 5.39 M |

Potential perturbation along the periodic direction (δφ rms over the domain) and its strongest mode:

| t (ns) | 5 | 10 | 20 | 30 | 50 | 80 | 100 |
|---|---|---|---|---|---|---|---|
| δφ rms, VEXPACE (mV) | 12.7 | 9.4 | 5.5 | 2.2 | 2.8 | 44.9 | 55.8 |
| δφ rms, WarpX (mV) | 19.5 | 13.6 | 6.2 | 2.0 | 7.1 | 41.7 | 54.5 |
| strongest mode, both codes | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 |

The current oscillations of the laminar hub follow each other cycle by cycle up to about 45 ns. After
that the flow is turbulent and the two runs agree statistically (the instability grows from particle
noise, and the codes use different random-number generators, so individual cycles cannot coincide).
The phase-space ring, its breakup at 10-20 ns and the final filled hub are the same in both codes.

![currents and phase space](results/cmp_overview.png)

![E along the periodic direction](results/cmp_Ey.png)

Wall time on an Apple-silicon Mac (single process): VEXPACE 4271 s with 5 threads, WarpX 17312 s.

## Results: argon, 100 mTorr

Electron elastic, excitation and ionization; Ar⁺ isotropic and backscatter scattering; the same
cross-section tables in both codes. Run to 40 ns: ionization fills the gap with slow Ar⁺ ions, which
reach 17 M macro-particles by 40 ns.

VEXPACE live monitor at 10 ns with 100 mTorr argon: electrons reach the anode (I_anode about −110 mA/m,
ionization adds to the 80 mA/m emitted), while in vacuum I_anode stays at 0.

![VEXPACE live monitor at 10 ns, Ar 100 mTorr](../../docs/images/gui_crossed_field_live_100mtorr.png)

Anode current (net, normalized by the emitted current; above 1 because ionization adds electrons) and
macro-particle counts, averaged over each window:

| Window | Anode current / emitted, VEXPACE | WarpX | Electrons, VEXPACE | WarpX | Ar⁺ ions, VEXPACE | WarpX |
|---|---|---|---|---|---|---|
| 0–10 ns | 1.038 | 1.049 | 1.10 M | 1.11 M | 0.98 M | 0.99 M |
| 10–20 ns | 1.426 | 1.427 | 1.46 M | 1.46 M | 4.07 M | 4.08 M |
| 20–30 ns | 1.508 | 1.509 | 1.67 M | 1.67 M | 8.03 M | 8.06 M |
| 30–40 ns | 1.558 | 1.560 | 2.21 M | 2.22 M | 12.9 M | 13.0 M |

The cathode current falls to nearly zero after 7 ns in both codes (|I_cathode| / I_emit < 0.002), and the
transient before it (the first cyclotron returns, 0–7 ns) is the same curve in both.

![currents and phase space, gas](results_gas/cmp_gas_overview.png)

**Why the gas curves lie on top of each other.** The two codes are run separately: VEXPACE writes its own
`history.csv` and particle files, and WarpX (a different program, run in a different conda environment) writes
`warpx_zy_gas.npz`. They use different random seeds (VEXPACE 12345, WarpX 1) and different random-number
generators, so every emitted particle and every collision is different. The results are therefore not identical:

| Quantity | VEXPACE | WarpX |
|---|---|---|
| Electrons at 40 ns | 2,717,861 | 2,733,327 |
| Ar⁺ ions at 40 ns | 15,643,297 | 15,712,608 |
| Anode current, 20–30 ns, raw (mean ± step-to-step std) | −120.8 ± 1.83 mA/m | −120.9 ± 1.81 mA/m |

The close agreement is expected for this case:

1. Both codes get the same inputs: geometry, emitted current, 0.1 eV Maxwellian emission, B field, mesh, and
   the same argon cross-section tables, which set the collision and ionization rates.
2. At 100 mTorr every electron collides many times. Collisions break the magnetic insulation and the
   current is set by these rates, not by the growth of random fluctuations.
3. The plotted quantities are sums over millions of macro-particles (and a 10-row running mean for the
   currents), so the statistical noise is below 1 %, thinner than the plotted line. In the phase-space
   panels the individual points are different particles; only the shape of the distribution is the same.

In vacuum the hub is unstable and grows from noise, so there the two runs follow each other only until the
instability saturates (about 45 ns) and agree afterwards in the averages, not cycle by cycle.

Wall time to 40 ns on an Apple-silicon Mac: VEXPACE about 1.4 h (5 threads), WarpX about 1.9 h (8 threads).
