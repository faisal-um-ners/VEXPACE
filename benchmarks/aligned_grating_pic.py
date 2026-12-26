"""10 µm checks for particle collection at exact Yee faces and absorbing ends."""
import json

import numpy as np

from picstudio.constants import c
from picstudio.core.simulation import Simulation
from picstudio.model.model import new_model
from picstudio.particles.aligned_wall import _clip_tracks
from picstudio.particles.kernels import esirkepov_2d


def check_tracks():
    h = 10e-6
    # Track 1 hits an interior side. Track 2 cuts through a solid corner even
    # though its two endpoints are in vacuum. Track 3 leaves an open end.
    metal = np.full((5, 5), -1, dtype=np.int32)
    metal[2, 1] = 7
    old = h*np.array([[1.7, 1.4], [1.7, 1.7], [4.8, 3.3]])
    end = h*np.array([[2.4, 1.4], [2.3, 2.1], [5.4, 3.4]])
    z, y = end.T.copy()
    flags = _clip_tracks(*old.T, z, y, 0., 0., h, h, metal)
    np.testing.assert_array_equal(flags, [17, 17, 2])
    np.testing.assert_allclose(z/h, [2, 2, 5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(y/h, [1.4, 1.9, 3.3 + 0.1/3], atol=1e-12, rtol=0)
    guard, size = 2, 10
    zeros = np.zeros(3)
    w = np.array([1., 2., 3.])
    fz, fy, _ = esirkepov_2d.serial(*old.T, z, y, zeros, zeros, zeros, w,
                                  3, -1., 0., 0., h, h, size, size, guard, 1, True)
    divergence = fz + fy
    divergence[1:] -= fz[:-1]
    divergence[:, 1:] -= fy[:, :-1]

    def charge(positions):
        weights = np.maximum(0.0, 1.0-np.abs(np.arange(size)[None, :, None] -
                                             (positions/h + guard)[:, None, :]))
        return -np.einsum("p,pi,pj->ij", w, weights[:, :, 0], weights[:, :, 1])

    residual = float(np.max(np.abs(charge(np.stack((z, y), axis=1))-charge(old)+divergence)))
    assert residual < 1e-12
    return dict(intersection_flags=flags.tolist(), max_nodal_charge_residual=residual)


def pulse_energy(absorbing, reverse):
    model = new_model(solver="electromagnetic")
    model["simulation"].update(conformal_cavity=True, em_conductors="pec only",
                               initial_field="none", cfl="0.9")
    model["parallel"].update(mode="threads", threads=2)
    model["domain"].update(z_min="0", z_max="1.6e-3", y_min="0", y_max="120e-6", nz="160", ny="12")
    model["objects"] = [dict(name="Aligned wall", shape="rectangle", material="conductor",
                             z0="0", z1="1.6e-3", y0="0", y1="10e-6")]
    for side, boundary in model["boundaries"].items():
        boundary.update(field="absorbing" if absorbing and side.startswith("z_") else "conductor",
                        particles="absorb")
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


if __name__ == "__main__":
    result = check_tracks()
    result["absorbing_energy_fraction"] = [pulse_energy(True, reverse) for reverse in (False, True)]
    result["closed_energy_fraction"] = pulse_energy(False, False)
    assert max(result["absorbing_energy_fraction"]) < 0.01, result
    assert 0.98 < result["closed_energy_fraction"] < 1.02, result
    print(json.dumps(result))
