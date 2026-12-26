"""Secondary electron emission: yields, geometry of births, charge and current bookkeeping."""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from picstudio import constants as C  # noqa: E402
from picstudio.core.simulation import Simulation  # noqa: E402
from picstudio.expr import Evaluator  # noqa: E402
from picstudio.model import model as M  # noqa: E402
from picstudio.particles.see import SurfaceSEE, elastic_peak, vaughan  # noqa: E402


def _sim(m):
    m["diagnostics"].update(history_every="1000000", field_every="100000000", particle_every="100000000",
                            live_every="100000000")
    return Simulation(m, write_output=False, out_dir=os.devnull, log=lambda x: None)


def test_vaughan_and_channels():
    # peak value at E_max, threshold, angular increase (Vaughan 1989)
    assert abs(vaughan(300.0, 0.0, 2.0, 300.0, 12.5, 1.0) - 2.0) < 1e-12
    assert vaughan(12.0, 0.0, 2.0, 300.0, 12.5, 1.0) == 0
    assert vaughan(300.0, 1.0, 2.0, 300.0, 12.5, 1.0) > 2.0
    assert abs(elastic_peak(10.0, 2.0, 10.0, 0.55, 14.0) - 0.55) < 1e-12
    s = SurfaceSEE({}, Evaluator(), "w")
    E = np.array([5.0, 50.0, 300.0, 2000.0])
    re, ri, dt = s.coefficients(E, 0 * E)
    total = vaughan(E, 0 * E, 2.0, 300.0, 12.5, 1.0)
    assert np.allclose(ri, 0.07 * total)
    assert np.allclose(dt, 0.90 * total)
    c = SurfaceSEE({"see_electron": "constant", "see_const_true": "0.4", "see_const_E_min": "10"},
                   Evaluator(), "w")
    assert np.allclose(c.coefficients(np.array([5.0, 20.0]), np.zeros(2))[2], [0.0, 0.4])


def _beam(geometry="1D-Z", see=None, n=4000, E=100.0, side="z_max", solver="electrostatic", objects=()):
    L = 1e-2
    m = M.new_model(geometry, solver)
    m["domain"].update(z_min="0", z_max=str(L), nz="20")
    if geometry != "1D-Z":
        m["domain"].update(y_min="0", y_max=str(L), ny="20")
        for s in ("y_min", "y_max"):
            m["boundaries"][s].update(field="periodic", particles="periodic")
    m["boundaries"][side].update(dict(see_enabled=True, **(see or {})))
    m["objects"] = list(objects)
    m["species"] = [{"name": "e", "preset": "electron"}]
    v = math.sqrt(2 * E * C.e / C.me)
    m["loaders"] = [{"name": "b", "species": "e", "z0": str(0.85 * L), "z1": str(0.95 * L), "y0": "0",
                     "y1": str(L), "density": "1", "ppc": str(n // (1 if geometry == "1D-Z" else 40)),
                     "temperature": "0", "drift": [repr(v), "0", "0"]}]
    m["simulation"].update(dt=repr(0.1 * L / v), relativistic=False)
    return m


def test_constant_yield_counts_and_wall_current():
    sim = _sim(_beam(see=dict(see_electron="constant", see_const_true="1.6", see_emission_law="normal",
                              see_true_T="1")))
    for _ in range(3):
        sim.step()
    c = sim.see.counts[0]
    assert c[0] > 0
    assert abs(c[3] / c[0] - 1.6) < 0.05
    # emitted electrons leave the wall (moving -z), born inside the domain
    sp = sim.species[0]
    back = sp.u0 < 0
    assert back.sum() > 0 and np.all(sp.z[back] < 1e-2)
    v1 = math.sqrt(2 * C.e / C.me)
    assert np.allclose(sp.u0[back], -v1)
    # net charge collected by the wall = incident - emitted
    expected = sim.species[0].q * (c[0] - c[3])
    assert abs(sim.coll_side[2] - expected) < 1e-9 * abs(expected)


def test_object_face_normal_and_births_outside():
    obj = {"name": "plate", "shape": "rectangle", "z0": "0.0095", "z1": "0.0100", "y0": "0.002", "y1": "0.008",
           "material": "conductor", "voltage": "0", "see_enabled": True, "see_electron": "constant",
           "see_const_true": "1", "see_emission_law": "normal", "see_true_T": "1"}
    m = _beam("2D-ZY", see=dict(see_electron="off"), objects=[obj])
    m["loaders"][0].update(y0="0.003", y1="0.007")
    sim = _sim(m)
    for _ in range(3):
        sim.step()
    f = 10
    c = sim.see.counts[sim.see.slot[f]]
    assert c[0] > 0 and abs(c[3] / c[0] - 1) < 1e-12
    sp = sim.species[0]
    back = sp.u0 < 0
    assert back.sum() == int(round(c[3] / sp.w[0]))
    # every secondary leaves the -z face along -z, outside the conductor
    assert np.allclose(sp.u1[back], 0) and np.all(sp.z[back] < 0.0095 + 1e-12)


def test_ion_gamma_and_species_choice():
    m = _beam(see=dict(see_electron="off", see_ion_gamma="2.5", see_species="sec"))
    m["species"] = [{"name": "i", "preset": "H+"}, {"name": "sec", "preset": "electron"}]
    v = math.sqrt(2 * 500 * C.e / C.SPECIES_PRESETS["H+"][1])
    m["loaders"][0].update(species="i", drift=[repr(v), "0", "0"])
    m["simulation"]["dt"] = repr(0.1 * 1e-2 / v)
    sim = _sim(m)
    for _ in range(3):
        sim.step()
    c = sim.see.counts[0]
    assert abs(c[5] / c[4] - 2.5) < 0.05
    assert sim.sp_by_name["sec"].n > 0


def test_dielectric_keeps_net_charge_only():
    """gamma = 1 from a charged dielectric: each incident electron's charge leaves with its secondary."""
    diel = {"name": "d", "shape": "rectangle", "z0": "0.0095", "z1": "0.0100", "y0": "0", "y1": "0.01",
            "material": "dielectric", "eps_r": "4", "collect_charge": True}
    q = []
    for gamma in ("0", "1"):
        d = dict(diel, see_enabled=gamma != "0", see_electron="constant", see_const_true=gamma,
                 see_emission_law="normal", see_true_T="1")
        m = _beam("2D-ZY", see=dict(see_electron="off"), objects=[d])
        sim = _sim(m)
        for _ in range(3):
            sim.step()
        q.append(sim.static_rhs.sum())
    assert q[0] < 0
    assert abs(q[1]) < 1e-9 * abs(q[0])


def test_em_charge_conservation_with_see():
    """Secondaries deposit their current from the wall, so Gauss's law stays satisfied in EM runs."""
    m = M.new_model("2D-ZY", "electromagnetic")
    m["domain"].update(z_min="0", z_max="0.01", nz="16", y_min="0", y_max="0.01", ny="16")
    m["boundaries"]["z_max"].update(see_enabled=True, see_electron="constant", see_const_true="1.5",
                                    see_true_T="5")
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["loaders"] = [{"name": "p", "species": "e", "z0": "0.006", "z1": "0.0099", "y0": "0.002", "y1": "0.008",
                     "density": "1e14", "ppc": "4", "temperature": "50", "drift": ["2e7", "0", "0"]}]
    m["simulation"]["n_steps"] = "30"
    sim = _sim(m)
    g, y = sim.grid, sim.yee

    def resid():
        Qn, _ = sim._deposit_charge()
        rho = Qn / g.node_volume
        div = ((y.E0[1:, 1:-1] - y.E0[:-1, 1:-1]) / g.dz + (y.E1[1:-1, 1:] - y.E1[1:-1, :-1]) / g.dy)
        return rho[1:-1, 1:-1] / C.eps0 - div, div
    r0, _ = resid()
    for _ in range(30):
        sim.step()
    assert sim.see.counts[0][3] > 0
    r1, d = resid()
    assert np.abs(r1 - r0).max() < 1e-9 * np.abs(d).max()


def test_local_mesh_object_see():
    m = M.new_model("2D-ZY")
    m["domain"].update(z_min="0", z_max="1", nz="8", y_min="0", y_max="1", ny="8")
    m["mesh_refinements"] = [dict(axis="local 2D", region_shape="rectangle", z0="0", z1="1", y0="0.3", y1="0.7",
                                  size="0.05", growth="1.2", buffer="0.02")]
    for side in ("y_min", "y_max"):
        m["boundaries"][side].update(field="neumann", particles="reflect")
    m["objects"] = [{"name": "t", "shape": "rectangle", "z0": "0.75", "z1": "0.875", "y0": "0.375", "y1": "0.625",
                     "material": "conductor", "voltage": "0", "see_enabled": True, "see_electron": "constant",
                     "see_const_true": "1", "see_emission_law": "normal", "see_true_T": "1"}]
    m["species"] = [{"name": "e", "preset": "electron"}]
    v = math.sqrt(2 * 100 * C.e / C.me)
    m["loaders"] = [{"name": "b", "species": "e", "z0": "0.6", "z1": "0.7", "y0": "0.45", "y1": "0.55",
                     "density": "1", "ppc": "8", "temperature": "0", "drift": [repr(v), "0", "0"]}]
    m["simulation"].update(dt=repr(0.04 / v), relativistic=False)
    m["parallel"].update(mode="serial", threads=1)
    sim = _sim(m)
    for _ in range(6):
        sim.step()
    c = sim.see.counts[0]
    assert c[0] > 0 and abs(c[3] - c[0]) < 1e-12 * c[0]
    sp = sim.species[0]
    back = sp.u0 < 0
    assert back.any()
    assert np.all(sp.z[back] < 0.75) and np.allclose(sp.u1[back], 0, atol=1e-6 * v)


def test_model_validation_rejects_bad_settings():
    m = _beam(see=dict(see_species="missing"))
    with pytest.raises(ValueError, match="does not exist"):
        _sim(m)
    m = _beam(see=dict(see_electron="constant", see_const_elastic="0.8", see_const_inelastic="0.5"))
    sim = _sim(m)
    with pytest.raises(ValueError, match="exceed 1"):
        for _ in range(3):
            sim.step()


def test_vaughan_1993_weighted_and_planar_cosine():
    from picstudio.particles.see import vaughan_1993
    # peak at E_max, threshold, (nearly) continuous high-energy tail at w = 3.6
    assert abs(vaughan_1993(250.0, 0.0, 2.5, 250.0, 19.34, 1.0) - 2.5) < 1e-12
    assert vaughan_1993(19.0, 0.0, 2.5, 250.0, 19.34, 1.0) == 0
    Ew = 19.34 + 3.6 * (250.0 - 19.34)
    lo, hi = vaughan_1993(np.array([Ew - 1e-6, Ew + 1e-6]), np.zeros(2), 2.5, 250.0, 19.34, 1.0)
    assert abs(lo / hi - 1) < 2e-3
    # weighted sampling: one particle out per particle in, weight x yield; planar cosine law: tangential
    # velocity only out of plane, <E> = 2T
    see = dict(see_electron="vaughan_1993", see_delta_max="2.5", see_E_max="250", see_E_0="19.34",
               see_sampling="weighted", see_emission_law="planar_cosine", see_true_T="3")
    sim = _sim(_beam(see=see, n=20000, E=250.0))
    w0 = sim.species[0].w.sum()
    n0 = len(sim.species[0].w)
    for _ in range(3):
        sim.step()
    sp = sim.species[0]
    assert len(sp.w) == n0
    assert abs(sp.w.sum() / w0 - 2.5) < 1e-9
    c = sim.see.counts[0]
    assert abs(c[3] / c[0] - 2.5) < 1e-9
    back = sp.u0 < 0
    assert np.all(sp.u1[back] == 0)
    E = 0.5 * C.me * (sp.u0[back] ** 2 + sp.u2[back] ** 2) / C.e
    assert abs(E.mean() / 6.0 - 1) < 0.02
    # split sampling is untouched by the new option: default stays "split"
    assert SurfaceSEE({}, Evaluator(), "w").sampling == "split"


@pytest.mark.parametrize("geometry", ["1D-Z", "2D-ZY"])
@pytest.mark.parametrize("solver", ["electrostatic", "electromagnetic"])
@pytest.mark.parametrize("side", ["z_min", "z_max"])
def test_secondaries_start_with_leapfrog_velocity(geometry, solver, side):
    """Energy and canonical momentum of a secondary, half a step after its birth step, are those of its birth."""
    m = _beam(geometry, see=dict(see_electron="constant", see_const_true="1", see_true_T="2",
                                 see_emission_law="normal"), side=side, solver=solver)
    m["loaders"] = []
    m["boundaries"]["z_max"].update(voltage="1000")                 # 1e5 V/m
    B = 0.04
    m["external_fields"] = [{"name": "B", "type": "uniform", "B": ["0", "0", str(B)]}]
    m["simulation"].update(dt="2e-12", em_conductors="held at their potentials")
    if solver == "electromagnetic":
        m["simulation"]["initial_field"] = "poisson"
        m["simulation"]["em_conductors"] = "rf-compatible dc bias"
    sim = _sim(m)
    sp, n, dt = sim.sp_by_name["e"], 4000, sim.dt
    wall, sign = (0.0, -1.0) if side == "z_min" else (1e-2, 1.0)
    z = np.full(n, wall - sign * 1e-9)
    y = np.full(n, 5e-3)
    sp.add(z, y, np.full(n, sign * 6e6), 0 * z, 0 * z, np.ones(n))
    old = sp.z.copy(), sp.y.copy()
    sp._z[:n] += sp.u0 * dt
    out = sim.see.process(sp, sim._boundaries(sp), *old)[0][1]
    # full-step velocity of the leapfrog orbit at the end of the birth step
    a = -C.e / C.me
    E = -1e5
    w = sim.hand * a * B
    u0, u1 = out["u0"], out["u1"]
    v0 = u0 + 0.5 * dt * (a * E + w * u1)
    v1 = u1 - 0.5 * dt * w * u0
    energy = 0.5 * C.me * (v0 ** 2 + v1 ** 2) / C.e + E * (out["z"] - wall)
    assert np.abs(energy - 2.0).max() < 0.004                       # was 0.08 eV without the half-step lag
    # drift momentum: only second-order terms in dt remain (165 m/s here; first order would be 5900 m/s)
    second_order = 0.25 * dt ** 2 * (abs(a * E * w) + w ** 2 * 8.4e5)
    assert np.abs(v1 + w * (out["z"] - wall)).max() < second_order
