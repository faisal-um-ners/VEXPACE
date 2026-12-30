# SPR oscillator with conformal PEC walls: VEXPACE vs WarpX

The 35-groove reentrant SPR of `bench_spr_mesh.py` (50 keV sheet beam) with perfectly conducting metal instead of
copper, run with the conformal walls of VEXPACE and with WarpX 26.12 (`ect` Maxwell solver, embedded boundary). Same
mesh, time step, beam, 100 T guide field, linear particle shape and no filter. The open sides differ: a graded
absorbing layer in VEXPACE, a PML in WarpX.

![Comparison](results/compare.png)

Growth rate at 1,000 A/m in 1/ns, and wave frequency in GHz:

| Cell size | VEXPACE | VEXPACE without the corner correction | WarpX | VEXPACE with WarpX's cut corners |
|---|---|---|---|---|
| 10 µm | 19.4, 667.6 | 25.4, 659.9 | 21.6, 666.2 | 22.1, 665.8 |
| 5 µm | 18.8, 667.6 | 23.1, 664.9 | 21.2, 666.5 | 21.4, 666.3 |
| 3.3 µm | 19.4, 667.4 | 21.5, 666.2 | 20.4, 666.9 | |
| 2.5 µm | 19.1, 667.5 | 20.5, 666.8 | 19.9, 667.2 | |

Two mesh errors separate the codes:

- **Sharp metal edges.** The field at the lips of the grooves is singular, and a plain mesh puts the wave frequency too
  low. VEXPACE corrects this at conformal walls (docs/THEORY.md section 5). Its growth rate then stays within 2 % and its
  frequency within 0.02 % of the mean from 10 to 2.5 µm. WarpX has no such correction.
- **Groove-bottom corners.** WarpX's embedded boundary draws one straight line through each cut cell. With the walls
  moved 1e-3 cell into the vacuum, as here, it cuts off half a cell in the two bottom corners of every groove (seen in
  its `face_areas`). The groove becomes too small, which raises the frequency and hides part of the first error. VEXPACE
  with the same cut corners and without its correction follows WarpX within about 2 %.

Without the beam, the mode of five grooves in a metal box at 631.59 GHz (finite-element reference) is found with these errors:

| Cell size | VEXPACE | VEXPACE without the corner correction | WarpX |
|---|---|---|---|
| 10 µm | -0.04 % | -1.42 % | -0.22 % |
| 5 µm | -0.01 % | -0.51 % | -0.22 % |
| 2.5 µm | +0.01 % | -0.10 % | -0.10 % |

As the mesh is refined, WarpX and the uncorrected VEXPACE runs both approach the corrected result. At 500 A/m the growth
rates are 9.7 and 9.2 /ns at 10 and 5 µm in VEXPACE, and 11.3, 11.0 and 10.4 /ns at 10, 5 and 3.3 µm in WarpX.
Saturation of this reentrant grating was not compared; see the straight grooves below.

`python compare.py` rebuilds the table and figure from the stored traces (thinned to about 0.034 ps). To rerun a case:
`python vexpace_run.py 5 1000 0 -` prints the time step, `python vexpace_run.py 5 1000 200 out.npz` (add `plain` or `cut` for the
other two columns) and
`python warpx_run.py 5 1000 200 TIME_STEP out.npz` (needs `pywarpx`) write the traces.

## Straight grooves: power after saturation

The same beam over 35 straight grooves, 60 µm deep, in copper and in lossless metal, at 10 and 5 µm. Results, explanation
and limits are in [docs/CONFORMAL_WALLS.md](../../docs/CONFORMAL_WALLS.md); the stored numbers and curves are in
`results/h60.json`.

- `python h60_compare.py` prints the table and draws the figure.
- `python h60_vexpace.py 10 1.6 conformal copper` runs one VEXPACE case (`staircase`, `plain`, `cut` and `cutall` are the others).
- `python h60_warpx.py 10 1000 2.0176e-14 out.npz copper trim` runs one WarpX case (`pec` and `ect` are the others).
