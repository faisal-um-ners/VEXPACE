"""Check the graded ends in the opt-in open copper cut-cell solver."""
import json
import numpy as np
from picstudio.constants import c, e, me
from picstudio.core.simulation import Simulation
from picstudio.model.model import new_model


def model_with_ends(absorbing):
    model = new_model(solver="electromagnetic")
    model["simulation"].update(conformal_cavity=True, conformal_open=True, em_conductors="pec only",
                               initial_field="none", cfl="0.9")
    model["parallel"].update(mode="threads", threads=2)
    model["domain"].update(z_min="0", z_max="1.6e-3", y_min="0", y_max="120e-6", nz="160", ny="12")
    model["objects"] = [dict(name="Aligned wall", shape="rectangle", material="surface_impedance", surface_sigma=5.8e7,
                             z0="0", z1="1.6e-3", y0="0", y1="12.5e-6")]
    for side, boundary in model["boundaries"].items():
        boundary.update(field="absorbing" if absorbing and side.startswith("z_") else "conductor",
                        particles="absorb")
    return model


def pulse_energy(absorbing, reverse):
    model = model_with_ends(absorbing)
    sim = Simulation(model, backend="cpu", write_output=False, log=lambda _: None)
    g, yee = sim.grid, sim.yee
    source = 0.8e-3
    direction = -1 if reverse else 1
    yee.E1[:] = np.exp(-((g.z[:, None]-source)/(70e-6))**2)*yee.m1
    centers = g.z[:-1] + g.dz/2
    yee.B2[:, 1:] = (-direction/c*np.exp(-((centers-source)/(70e-6))**2))[:, None]
    initial = yee.energy()
    for _ in range(550):
        sim.step()
    return float(yee.energy()/initial)


def particle_exit():
    model = model_with_ends(True)
    model["species"] = [{"name": "beam", "preset": "electron"}]
    sim = Simulation(model,backend="cpu",write_output=False,log=lambda _:None)
    beam = sim.species[0]
    gamma = 1+50e3*e/(me*c*c)
    speed = gamma*c*np.sqrt(1-gamma**-2)
    beam.add(np.array([13e-6,sim.grid.z_max-13e-6]),np.array([47e-6,71e-6]),
             np.array([-speed,speed]),np.zeros(2),np.zeros(2),np.ones(2))
    for _ in range(25):
        sim.step()
    assert not beam.n
    np.testing.assert_allclose(sim.coll_side[1:3],[-e,-e],rtol=1e-12,atol=0)
    return sim.coll_side[1:3].tolist()


if __name__ == "__main__":
    result = dict(absorbing_energy_fractions=[pulse_energy(True, r) for r in (False, True)],
                  closed_energy_fraction=pulse_energy(False, False),
                  particle_charge_at_open_ends_C_per_m=particle_exit())
    assert result["closed_energy_fraction"] > 0.9, result
    assert max(result["absorbing_energy_fractions"]) < 0.01, result
    print(json.dumps(result))
