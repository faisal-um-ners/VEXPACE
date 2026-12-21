# 2D crossed-field diode: VEXPACE vs WarpX

A magnetically insulated planar diode run with the same setup in VEXPACE (`electrostatic_mcc`, 2D-ZY)
and in WarpX (electrostatic, 2D Cartesian, PICMI). Nothing is shared between the two codes except the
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
| Gas | none (VEXPACE: Ar at 10⁻⁵ mTorr, about one collision in the whole run) |

VEXPACE solves Poisson with P1 finite elements and uses Boris leapfrog with the emitter's own
birth-time sub-step. WarpX solves Poisson with MLMG finite differences and injects particles from Python
at the start of each step.

## Files

- `vexpace_crossed_field_2d.pic.json`: VEXPACE model.
  Run: `python -m picstudio run vexpace_crossed_field_2d.pic.json --out vexpace_out`
- `warpx_crossed_field_2d.py`: WarpX PICMI script (needs `pywarpx`); writes `warpx_zy.npz`.
  Run: `python warpx_crossed_field_2d.py`
- `compare.py`: makes the figures and `results/compare.json`.
  Run: `python compare.py vexpace_out warpx_zy.npz results`

## Results

Currents are normalized by the emitted current (80.1 mA/m). "Cathode return" is the fraction of emitted
current that comes back to the cathode; no electron reaches the anode in either code (B > B_H).

| Window | Cathode return, VEXPACE | Cathode return, WarpX | Macro-electrons, VEXPACE | Macro-electrons, WarpX |
|---|---|---|---|---|
| 0-10 ns | 0.789 | 0.792 | 0.920 M | 0.948 M |
| 10-30 ns | 0.811 | 0.814 | 3.16 M | 3.18 M |
| 30-60 ns | 0.966 | 0.966 | 5.17 M | 5.17 M |
| 60-100 ns | 0.992 | 0.996 | 5.39 M | 5.39 M |

Potential perturbation along the periodic direction (δφ rms over the domain) and its strongest mode:

| t (ns) | 5 | 10 | 20 | 30 | 50 | 80 | 100 |
|---|---|---|---|---|---|---|---|
| δφ rms, VEXPACE (mV) | 12.7 | 9.4 | 5.5 | 2.2 | 4.2 | 55.9 | 54.9 |
| δφ rms, WarpX (mV) | 19.5 | 13.6 | 6.2 | 2.0 | 7.1 | 41.7 | 54.5 |
| strongest mode, both codes | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 | m = 1 |

The current oscillations of the laminar hub follow each other cycle by cycle up to about 45 ns. After
that the flow is turbulent and the two runs agree statistically (the instability grows from particle
noise, and the codes use different random-number generators, so individual cycles cannot coincide).
The phase-space ring, its breakup at 10-20 ns and the final filled hub are the same in both codes.

![currents](results/cmp_currents.png)

![phase space](results/cmp_phase.png)

![E along the periodic direction](results/cmp_Ey.png)

Wall time on an Apple-silicon Mac (single process): VEXPACE 5753 s with 5 threads, WarpX 17312 s.
