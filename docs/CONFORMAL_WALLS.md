# Conformal walls: how they work, and how they differ from WarpX

Conformal walls let a 2D electromagnetic run use the true metal surface instead of a stair-step of whole cells. This page
explains the method, compares it with the conformal solver of WarpX 26.12 (`ect`), and shows where it does better and
where that has not been shown. Settings and limits are in the [README](../README.md) under *Wall treatment*, and the
equations are in [THEORY](THEORY.md) section 5.

## How it works in VEXPACE

1. **Cut the cells at the true wall.** For every grid edge the solver calculates the length that lies in vacuum, and for
   every cell the vacuum area. The exact polygon of the metal is used, so a cell can keep a corner of any shape.
2. **Use those lengths and areas in Faraday's law.** B in a cell changes with the sum of E times open length around the
   cell, divided by the open area. Full cells keep the normal Yee equations.
3. **Merge very small cells.** A cell with less than 15 % of its area in vacuum shares one B with a neighbour, so it
   does not force a tiny time step. E on the edge between the two is adjusted so that particles there still feel the right field.
4. **Correct the field at sharp metal corners.** At a sharp edge the field rises without limit, and a normal mesh
   averages it wrongly. Resonances then come out too low. The shape of the field close to the corner is known
   exactly, so the solver multiplies the permittivity of the grid edges within two cells by a known ratio. Nothing is fitted. Gauss's
   law, charge conservation and the energy balance stay exact.
5. **Add wall loss if wanted.** The surface impedance (SIBC) acts on the true wall length.
6. **Stop particles at the true wall.** Their current is deposited up to the point of impact.

The code is in `picstudio/fields/open_conformal.py` (cells and fields), `conformal_step.py` (fast field step),
`metal_corners.py` (corner correction) and `picstudio/particles/open_cut_geometry.py` (wall geometry).

## How it differs from WarpX

| | VEXPACE conformal | WarpX conformal (`ect`) |
|---|---|---|
| Shape of a cut cell | exact polygon, corners included | one straight line between the two points where the wall crosses the cell edges |
| Inner corner, such as a groove bottom, on a grid point | the cell stays whole | half of the cell becomes metal |
| Sharp metal edges | field corrected | plain mesh equations |
| Very small cells | merged with a neighbour | borrow area from neighbours |
| Metal loss | surface impedance on the true wall | perfect metal only |
| Dimensions and hardware | 2D-ZY and 2D-RZ, CPU | 2D and 3D, CPU and GPU |

![Corner cells of a groove in both codes](images/conformal_corners.png)

The WarpX entries come from reading the source of WarpX 26.12 and AMReX 26.12:

- The straight cut is made in AMReX,
  [`AMReX_EB2_2D_C.cpp`](https://github.com/AMReX-Codes/amrex/blob/26.12/Src/EB/AMReX_EB2_2D_C.cpp#L5-L139).
  The cell areas that WarpX built for the grating below were also printed: every groove-bottom corner cell had half
  its area. This happens with the walls exactly on the grid lines too.
- E is updated with the normal Yee equations,
  [`EvolveE.cpp`](https://github.com/BLAST-WarpX/warpx/blob/26.12/Source/FieldSolver/FiniteDifferenceSolver/EvolveE.cpp#L90).
  We found no corner correction in the field-solver and embedded-boundary files.

## What this changes: a grating with sharp teeth

The test is a Smith–Purcell grating with 35 straight grooves, 60 µm deep and 60 µm wide with a period of 120 µm,
and a 50 keV, 1,000 A/m sheet beam. All walls lie on grid lines, so stair-step and conformal walls describe the same metal.
The power is what leaves through the top, left and right after the wave has stopped growing.

| Metal | Run | 10 µm cells | 5 µm cells | Frequency, 10 / 5 µm |
|---|---|---|---|---|
| Copper | **VEXPACE, conformal** | **0.182 MW/m** | **0.176 MW/m** | 685.9 / 686.0 GHz |
| Copper | VEXPACE, stair-step | 0.892 | 0.443 | 681.8 / 684.6 |
| Copper | WarpX, plain Yee mesh | 0.951 | 0.456 | 681.7 / 684.6 |
| Lossless | **VEXPACE, conformal** | **0.264** | **0.257** | 686.7 / 686.7 |
| Lossless | WarpX, conformal | 0.147 | 0.366 | 686.9 / 686.4 |
| Lossless | VEXPACE, no corner correction | 1.531 | | 682.7 |
| Lossless | WarpX, plain Yee mesh | 1.564 | | 682.6 |
| Lossless | VEXPACE, no correction and WarpX's cut corners | 0.139 | 0.384 | 687.0 / 686.5 |

![Radiated power of the grating in VEXPACE and WarpX](images/spr_h60_warpx.png)

- **The corners explain the difference.** VEXPACE with WarpX's treatment of the corners gives WarpX's conformal power within
  about 5 %. With no correction and whole corner cells, the two codes agree within about 2 %. The beam, the current, the open
  sides and the power measurement are therefore not the cause.
- **The two mesh errors in WarpX act against each other.** Without the corner correction the power is much too high; the cut
  corners lower it. The balance changes with the cell size, so the power goes from 0.147 to 0.366 MW/m.
- **Stair-step walls and WarpX's plain mesh share the first error.** Both halve from 10 to 5 µm and move toward the
  conformal result.

## Where VEXPACE conformal does better

- **It needs fewer cells for sharp-edged gratings.** From 10 to 5 µm its final power changes by about 3 %. The other methods
  change by a factor of 2 or more.
- **Its groove resonance is closer to an independent solution.** For five reentrant grooves in a metal box, a
  finite-element calculation gives 631.59 GHz. At 10 µm VEXPACE is 0.04 % low and WarpX 0.22 %
  ([`benchmarks/warpx_spr`](../benchmarks/warpx_spr/README.md)).
- **Conformal walls can be lossy.** Copper and conformal walls work in one run.

## What has not been shown

- **The final power has no independent confirmation.** That it hardly changes with the mesh is a good sign, not a proof. WarpX
  conformal has not converged at 5 µm, and no run was made on a finer mesh.
- **It is not better for every problem.** For smooth walls (a curved cavity and a round rod,
  [`benchmarks/warpx_conformal`](../benchmarks/warpx_conformal/README.md)) the two codes agree within 0.4 % on the finest mesh.
- **The numbers hold for this geometry and beam.** Repeat your own run on a finer mesh before you publish a result.
- **WarpX does things that VEXPACE conformal does not:** 3D, GPUs and very large runs.

Details of the runs:

- **Domain:** 1.5 mm of vacuum above the grating and shorter ends than in the example file. This lowers the VEXPACE power by 2 to 4 % at 10 µm.
- **Copper in WarpX:** WarpX has no surface impedance, so its copper wall is a lossy layer, one cell thick, that is matched to
  copper at 685 GHz.
- **Cut corners in VEXPACE:** at 10 µm the inner corners beside the cathode and the collector are cut as well; at 5 µm only
  those of the grooves.

The scripts are `h60_vexpace.py`, `h60_warpx.py` and `h60_compare.py` in `benchmarks/warpx_spr`.
