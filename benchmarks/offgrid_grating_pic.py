"""Copper wall crossings and a transported 50 keV beam on a 10 µm grid."""
import json

import numpy as np

from conformal_wall_trajectories import continuity
from picstudio.constants import c, e, me
from picstudio.core.simulation import Simulation
from picstudio.model.model import new_model
from picstudio.particles.grating_wall import cross


def run():
    model = new_model("2D-ZY", "electromagnetic")
    model["simulation"].update(conformal_cavity=True, conformal_grating=True,
                               em_conductors="pec only", initial_field="none", cfl="0.8")
    model["parallel"].update(mode="serial", threads=1)
    model["domain"].update(z_min=0, z_max=500e-6, y_min=0, y_max=240e-6, nz=50, ny=24)
    for boundary in model["boundaries"].values():
        boundary.update(field="conductor", particles="absorb")
    floor_um = np.array([[27,47], [102,47], [131,83], [173,83], [207,46],
                         [251,46], [279,84], [324,84], [359,46], [469,46]])
    vacuum = np.vstack((floor_um, [469,207], [27,207]))*1e-6
    model["objects"] = [
        dict(name="Copper", shape="rectangle", material="surface_impedance", surface_sigma=5.8e7,
             z0=0, z1=500e-6, y0=0, y1=240e-6, record_current=True),
        dict(name="Nonconvex vacuum", shape="polygon", material="vacuum",
             points=";".join(f"{z:.16g},{y:.16g}" for z,y in vacuum),
         ),
    ]
    model["species"] = [{"name": "beam", "preset": "electron"}]
    sim = Simulation(model, backend="cpu", write_output=False, log=lambda _: None)
    yee = sim.yee
    assert yee.offgrid_grating and yee.wall_cells.size
    exact_area = np.sum(cross(vacuum,np.roll(vacuum,-1,axis=0)))/2
    np.testing.assert_allclose(yee.area.sum(), exact_area, rtol=1e-12)
    np.testing.assert_allclose(yee.perimeter.sum(),
                               np.linalg.norm(np.roll(vacuum,-1,axis=0)-vacuum,axis=1).sum(), rtol=1e-12)
    concave_cells = set()
    for i in range(sim.grid.nz):
        for j in range(sim.grid.ny):
            p, _ = yee.wall_trajectory.cell(i,j)
            sides = np.roll(p,-1,axis=0)-p
            if np.any(cross(sides,np.roll(sides,-1,axis=0)) < -1e-22):
                concave_cells.add((i,j))
    assert len(concave_cells) >= 2

    gamma = 1+50e3*e/(me*c*c)
    speed = c*np.sqrt(1-gamma**-2)
    n = 96
    # Three strips intercept the first tooth, the second tooth after crossing
    # below the top of a cut cell, and the far copper end wall.
    z = np.linspace(62e-6,70e-6,n)
    y = np.r_[np.linspace(64e-6,72e-6,n//3),
              np.linspace(83.4e-6,83.7e-6,n//3),np.linspace(124e-6,132e-6,n//3)]
    weights = np.full(n,1000*8e-6/(n*e*speed))
    beam = sim.species[0]
    beam.add(z,y,np.full(n,gamma*speed),np.zeros(n),np.zeros(n),weights)
    residuals, hits = [], []
    visited = set()
    deposit = yee.deposit_cut

    def logged(old, new, q, fz, fy, guard):
        visited.add(yee.wall_trajectory.index(old))
        result = deposit(old,new,q,fz,fy,guard)
        residuals.append(continuity(result,q))
        if result["collected"]:
            hits.append(result["end"])
        return result

    yee.deposit_cut = logged
    peak_energy = 0.
    for _ in range(650):
        sim.step()
        energy = yee.energy()
        assert np.isfinite(energy)
        peak_energy = max(peak_energy,energy)
        if not beam.n:
            break
    hits = np.array(hits)
    assert len(hits) == n and max(residuals) < 1e-9 and peak_energy > 0
    first = hits[:,0] < 200e-6
    lower = hits[:,0] < 400e-6
    assert first.sum() == n//3 and lower.sum() == 2*n//3
    assert visited & concave_cells
    np.testing.assert_allclose(hits[lower,1],np.interp(hits[lower,0],*(floor_um.T*1e-6)),
                               atol=3e-13, rtol=0)
    np.testing.assert_allclose(hits[~lower,0],469e-6,atol=3e-13,rtol=0)
    expected = -e*weights.sum()
    np.testing.assert_allclose(sum(yee.collected_surface_charge.values()),expected,rtol=1e-9)
    np.testing.assert_allclose(sim.coll_obj[0],expected,rtol=1e-9)
    transit_steps = sim.step_count
    for _ in range(600):
        sim.step()
        assert np.isfinite(yee.energy()) and yee.energy()<1.2*peak_energy
    print(json.dumps(dict(grid_um=sim.grid.dz*1e6, beam_keV=50, particles=n,
                          sloped_wall_hits=int(lower.sum()), far_wall_hits=int((~lower).sum()),
                          concave_cells=len(concave_cells), concave_cells_visited=len(visited & concave_cells),
                          transit_steps=transit_steps, steps=sim.step_count,
                          collected_charge_C_per_m=sim.coll_obj[0],
                          max_trajectory_continuity_error=max(residuals),
                          peak_field_energy_J_per_m=peak_energy)))


if __name__ == "__main__":
    run()
