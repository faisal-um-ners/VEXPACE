# SPR oscillator with conformal PEC walls: VEXPACE vs WarpX

The 35-groove reentrant SPR of `bench_spr_mesh.py` (50 keV sheet beam) with perfectly conducting metal instead of
copper, run with the conformal walls of VEXPACE and with WarpX 26.12 (`ect` Maxwell solver, embedded boundary). Same
mesh, time step, beam, 100 T guide field, linear particle shape and no filter. The open sides differ: a graded
absorbing layer in VEXPACE, a PML in WarpX.

![Comparison](results/compare.png)

| Cell size | Growth rate at 1,000 A/m, VEXPACE | WarpX | Difference | Frequency difference |
|---|---|---|---|---|
| 10 µm | 25.4 /ns | 21.6 /ns | +18 % | -0.94 % |
| 5 µm | 23.1 /ns | 21.2 /ns | +9 % | -0.24 % |
| 3.3 µm | 21.5 /ns | 20.4 /ns | +5 % | -0.10 % |
| 2.5 µm | 20.5 /ns | 19.9 /ns | +3 % | -0.05 % |

At 500 A/m the growth rates differ by 17, 14 and 8 % at 10, 5 and 3.3 µm. The codes approach each other as the mesh is
refined. VEXPACE changes more with the mesh, so its 10 µm growth rate is further from the fine-mesh result. Neither
code is fully converged at 2.5 µm. Saturation was not compared.

`python compare.py` rebuilds the table and figure from the stored traces (thinned to about 0.034 ps). To rerun a case:
`python vexpace_run.py 5 1000 0 -` prints the time step, `python vexpace_run.py 5 1000 200 out.npz` and
`python warpx_run.py 5 1000 200 TIME_STEP out.npz` (needs `pywarpx`) write the traces.
