# Conformal walls: VEXPACE vs WarpX

Two problems with curved metal walls, run with the conformal walls of VEXPACE (2D-ZY) and with WarpX (2D
Cartesian, `ect` Maxwell solver, embedded boundary). Only the physical numbers in `setup.py` are shared.

- **pulse**: a Gaussian magnetic pulse in a lossless elliptical cavity (1.05 x 0.75 mm half axes, tilted by
  27 degrees) with an off-centre round rod. No exact solution exists; the field at one point is compared for 40 ps.
- **beam**: an electron slab (10^18 m^-3, 0.3 c) drifts onto a grounded round rod in a grounded box. The field at
  one point and the number of electrons left are compared for 24 ps.

Both codes use the same mesh, time step limit, linear particle shape, no current filter, and 16 particles per cell.

![Comparison](results/compare.png)

| Case | Mesh | Conformal vs WarpX, same mesh | Stair-step vs WarpX, same mesh |
|---|---|---|---|
| pulse, B at the probe (rms) | 48 x 48 | 5.8 % | 109 % |
| pulse | 96 x 96 | 0.47 % | 95 % |
| pulse | 192 x 192 | 0.11 % | 60 % |
| beam, B at the probe (rms) | 80 x 80 | 0.64 % | 1.9 % |
| beam | 160 x 160 | 0.36 % | 1.0 % |
| beam, electrons left at 24 ps | 80 x 80 | -0.03 % | +3.8 % |
| beam, electrons left at 24 ps | 160 x 160 | -0.00 % | +2.5 % |

The rms numbers for the pulse on coarse meshes are large because small frequency errors add up to phase errors over many
reflections. The two codes approach each other as the mesh is refined.

Run `python warpx_run.py pulse 96 results/warpx_pulse_96.npz` (needs `pywarpx` with embedded boundaries;
the WarpX traces are stored) and `python compare.py` (about a minute).
