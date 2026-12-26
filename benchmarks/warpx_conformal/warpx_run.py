"""WarpX side (2D Cartesian, ECT conformal solver, embedded boundary); needs pywarpx.

    python warpx_run.py pulse 48 warpx_pulse_48.npz
    python warpx_run.py beam 80 warpx_beam_80.npz

WarpX x is VEXPACE z, WarpX z is VEXPACE y; B_y is then VEXPACE B_x with the same sign.
"""
import sys

import numpy as np
from pywarpx import picmi

import setup as S

case, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
low, high = (-S.HALF, S.HALF) if case == "pulse" else (0.0, S.BOX)
h = (high - low) / n
dt = S.time_step(h)
sides = dict(lower_boundary_conditions=["dirichlet"] * 2, upper_boundary_conditions=["dirichlet"] * 2,
             lower_boundary_conditions_particles=["absorbing"] * 2,
             upper_boundary_conditions_particles=["absorbing"] * 2)
grid = picmi.Cartesian2DGrid(number_of_cells=[n, n], lower_bound=[low] * 2, upper_bound=[high] * 2,
                             warpx_max_grid_size=1024, warpx_blocking_factor=8, **sides)
solver = picmi.ElectromagneticSolver(grid=grid, method="ECT", cfl=S.CFL)
if case == "pulse":         # the embedded body is where the function is positive
    co, si = np.cos(S.TILT), np.sin(S.TILT)
    wall = (f"max((({co}*x+{si}*z)/{S.A})**2+((-{si}*x+{co}*z)/{S.B})**2-1,"
            f"1-((x-({S.ROD[0]}))**2+(z-({S.ROD[1]}))**2)/{S.ROD[2]}**2)")
    steps = int(S.PULSE_TIME / dt)
else:
    wall = f"{S.CYL[2]}**2-(x-{S.CYL[0]})**2-(z-{S.CYL[1]})**2"
    steps = int(S.BEAM_TIME / dt)
sim = picmi.Simulation(solver=solver, max_steps=steps, verbose=0, particle_shape=1,
                       warpx_embedded_boundary=picmi.EmbeddedBoundary(implicit_function=wall),
                       warpx_current_deposition_algo="esirkepov", warpx_field_gathering_algo="energy-conserving",
                       warpx_use_filter=False, warpx_serialize_initial_conditions=True)
if case == "pulse":
    z, y, s = S.PULSE
    sim.add_applied_field(picmi.AnalyticInitialField(
        Ex_expression="0", Ey_expression="0", Ez_expression="0", Bx_expression="0", Bz_expression="0",
        By_expression=f"1e-3*exp(-((x-({z}))**2+(z-({y}))**2)/(2*{s}**2))"))
else:
    z0, z1, y0, y1 = S.SLAB
    electrons = picmi.Species(particle_type="electron", name="electrons",
                              initial_distribution=picmi.UniformDistribution(
                                  density=S.DENSITY, lower_bound=[z0, None, y0], upper_bound=[z1, None, y1],
                                  directed_velocity=[S.UZ, 0, 0]))
    sim.add_species(electrons, layout=picmi.GriddedLayout(n_macroparticle_per_cell=[4, 4], grid=grid))
sim.initialize_inputs()
sim.initialize_warpx()
B2 = sim.fields.get("Bfield_fp", dir="y", level=0)
probe = S.PROBE if case == "pulse" else S.BEAM_PROBE
signal, charge = [], []
if case == "beam":
    from pywarpx.particle_containers import ParticleContainerWrapper
    pc = ParticleContainerWrapper("electrons")
for _ in range(steps):
    sim.step(1)
    signal.append(S.fine_probe(np.array(B2[...]).squeeze()[:n, :n], *probe, low, low, h))
    if case == "beam":
        charge.append(sum(w.sum() for w in pc.get_particle_weight()))
np.savez(out, B=signal, charge=charge, dt=dt, n=n)
print("done", case, n, steps)
