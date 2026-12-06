# Planar macroscopic material

The `macroscopic` object assigns conductivity, relative permittivity and relative permeability to its volume in the planar electromagnetic Yee solver. The existing `conductor` object remains PEC. Particles in a macroscopic volume follow the fields, as in the WarpX volume material runs.

Ampère's law uses the curl of B/μ. Ohmic damping is backward Euler. Spatially varying material properties are averaged onto the appropriate Yee locations. The existing absorber is unchanged. The material CFL bound includes the mixed cell interfaces.

## Flat copper wall

Run `python benchmarks/macroscopic_flat_wall.py` from the checkout with the package available. A normal incident wave at 656.1 GHz enters a wall using the same effective copper coefficients as the matched WarpX deck. The script measures the internal tangential E/H and the magnetic decay length. It compares these to the exact homogeneous medium expressions, including displacement current.

| Cell size | Complex impedance error | Skin-depth error |
| --- | ---: | ---: |
| 2.5 µm | 2.41% | 0.51% |
| 1.25 µm | 0.55% | 0.04% |

The grating example matches the macroscopic coefficients, geometry, grid spacing, beam current and energy, guide field, and probe coordinates. It uses VEXPACE's graded absorber, injection and field update. The 3 ns grating run and a direct comparison to a WarpX grating trace are separate validation steps.
