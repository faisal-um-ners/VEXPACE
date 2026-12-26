# Relativistic diode and planar magnetron: VEXPACE vs WarpX

The examples `relativistic_diode_rz_em` (coaxial line, 300 kV pulse, explosive emission) and `planar_magnetron_em`
(170 kV, 0.16 T, six cavities) in VEXPACE and in WarpX 26.12. Only the physical numbers are shared.

Both codes use the same mesh and time step, linear particle shape, Boris pusher, Esirkepov deposition,
energy-conserving gathering and no filter. The magnetron runs without field smoothing (the example uses one pass).
WarpX has no Gauss-law emitter, no TEM port and no supply that holds an electrode voltage. The scripts add them from
Python, so these parts are the same model in both codes and are not checked independently.

Relativistic diode, average from 2 to 3 ns (VEXPACE minus WarpX):

| Quantity | 20 cells in the gap | 40 cells | 60 cells |
|---|---|---|---|
| line voltage | -1.8 % | -1.4 % | -1.0 % |
| anode current | +2.6 % | +1.8 % | +1.5 % |
| charge in the gap | +4.4 % | +2.9 % | +2.3 % |

The codes approach each other as the mesh is refined. The example itself uses 20 cells.

Planar magnetron, average from 10 to 16 ns (3 VEXPACE and 2 WarpX runs with different seeds):

| Quantity | VEXPACE | WarpX | Difference |
|---|---|---|---|
| emitted current (kA/m) | 50.5 | 51.3 | -1.6 % |
| anode current (kA/m) | 34.3 | 35.0 | -2.2 % |
| current back to the cathode (kA/m) | 16.2 | 16.3 | -0.4 % |
| charge in the gap (uC/m) | 13.96 | 13.99 | -0.2 % |
| cavity field, rms (MV/m) | 23.9 | 24.9 | -3.8 % |
| frequency (GHz) | 5.711 | 5.711 | 0.0 % |

The cavity field is the largest difference. Its cause is not known; the mesh was not refined for this case.
The number of macroparticles is not compared, because their weights differ.

`python run_vexpace.py` and the `*_warpx.py` scripts make the runs (usage in each file), and
`python compare.py` prints these tables from `results/`.
