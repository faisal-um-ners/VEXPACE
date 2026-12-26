"""Particle kernels against the equations they are written from."""
import os

import numpy as np
import pytest

from picstudio.core.simulation import Simulation
from picstudio.fields.fdtd import binomial_filter
from picstudio.model import model as M
from picstudio.particles import kernels as K

NZ, NY, G = 12, 9, 3
C2 = K.C_LIGHT ** 2


def particles(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng, rng.uniform(3, NZ - 3, n), rng.uniform(3, NY - 3, n), rng.normal(0, 1e8, (3, n)), rng.uniform(1, 2, n)


@pytest.mark.parametrize("step", [1e-7, 0.9, 2.6])        # below and above one cell per step
@pytest.mark.parametrize("chunks", [1, 3])
def test_current_satisfies_the_continuity_equation(step, chunks):
    rng, z, y, u, w = particles()
    zn, yn = z + rng.uniform(-step, step, z.size), y + rng.uniform(-step, step, z.size)
    kernel = K.esirkepov_2d if chunks > 1 else K.esirkepov_2d.serial
    Fz, Fy, Q2 = kernel(z, y, zn, yn, *u, w, z.size, 1.0, 0., 0., 1., 1., NZ + 1 + 2 * G, NY + 1 + 2 * G,
                        G, chunks, False)
    out = Fz.copy()
    out[1:] -= Fz[:-1]
    out += Fy
    out[:, 1:] -= Fy[:, :-1]
    before, after = (K.deposit_2d.serial(a, b, w, z.size, 1.0, 0., 0., 1., 1., NZ, NY, 1)
                     for a, b in ((z, y), (zn, yn)))
    np.testing.assert_allclose(out[G:-G, G:-G], before - after, atol=1e-12)
    assert Q2.sum() == pytest.approx((w * u[2]).sum(), rel=1e-12)
    Fz1, Q1, _ = K.esirkepov_1d.serial(z, zn, *u, w, z.size, 1.0, 0., 1., NZ + 1 + 2 * G, G, 1, False)
    np.testing.assert_allclose(Fz1, Fz.sum(axis=1), atol=1e-12)
    assert Q1.sum() == pytest.approx((w * u[1]).sum(), rel=1e-12)


@pytest.mark.parametrize("pusher", [K.BORIS, K.VAY, K.HIGUERA_CARY])
def test_magnetic_field_keeps_the_energy(pusher):
    u = np.array([2e8, -3e8, 5e8])
    v = K._momentum.py_func(*u, 0., 0., 0., 3., -1., 2., -1.76e11, 1e-12, 1.0, 1 / C2, pusher)
    assert np.dot(v, v) == pytest.approx(np.dot(u, u), rel=1e-13)


@pytest.mark.parametrize("pusher", [K.VAY, K.HIGUERA_CARY])
def test_relativistic_crossed_field_drift_is_force_free(pusher):
    # E + v x B = 0 for v along z with E along y and B along x (right-handed z, y, x -> hand = -1)
    beta, B = 0.99, 0.2
    u0 = beta * K.C_LIGHT / np.sqrt(1 - beta ** 2)
    v = np.array([u0, 0., 0.])
    E = beta * K.C_LIGHT * B
    for sign in (1, -1):
        out = np.array(K._momentum.py_func(*v, 0., sign * E, 0., 0., 0., sign * -B, -1.76e11, 5e-12, -1.0,
                                           1 / C2, pusher))
        np.testing.assert_allclose(out, v, atol=1e-6 * u0)


@pytest.mark.parametrize("source", [0, 1, 2])
@pytest.mark.parametrize("pusher", [0, 1, 2])
@pytest.mark.parametrize("rz", [False, True])
def test_one_pass_push_equals_gather_then_push(source, pusher, rz):
    rng, z, y, u, _ = particles(seed=1)
    n, dz, dy = z.size, 1e-4, 2e-4
    F = rng.normal(size=(6, NZ + 1, NY + 1)) * np.array([1e6] * 3 + [1.0] * 3)[:, None, None]
    phi, hz, hy = rng.normal(size=(NZ + 1, NY + 1)), np.full(NZ, dz), np.full(NY, dy)
    yee = [rng.normal(size=s) for s in ((NZ, NY + 1), (NZ + 1, NY), (NZ + 1, NY + 1), (NZ + 1, NY),
                                        (NZ, NY + 1), (NZ, NY))]
    P = np.empty((6, n))
    K.gather_nodal_2d(F, z, y, n, NZ, NY, P)
    if source == 1:
        K.gather_ec_es_2d(phi, z, y, hz, hy, n, NZ, NY, P)
    elif source == 2:
        K.gather_ec_yee_2d(*yee, z, y, n, NZ, NY, P)
    push = (-1.76e11, 1e-13, 1.0 if rz else -1.0)
    a = [z * dz, y * dy, *u.copy()]
    b = [x.copy() for x in a]
    K.push_fields_2d(*a, n, P, *push, rz, 1 / C2, pusher, True)
    K.gather_push_2d(*b, n, 0., 0., dz, dy, NZ, NY, True, F, source, phi, hz, hy, *yee, *push, rz, 1 / C2, pusher)
    for x, v in zip(b, a):
        np.testing.assert_allclose(x, v, rtol=1e-9, atol=1e-12 * np.abs(v).max())
    if rz:
        return
    P = np.empty((6, n))
    K.gather_nodal_1d(F[:, :, 0], z, n, NZ, P)
    if source == 1:
        K.gather_ec_es_1d(phi[:, 0], z, hz, n, NZ, P)
    elif source == 2:
        K.gather_ec_yee_1d(yee[0][:, 0], yee[1][:, 0], yee[2][:, 0], yee[4][:, 0], yee[5][:, 0], z, n, NZ, P)
    a = [z * dz, *u.copy()]
    b = [x.copy() for x in a]
    K.push_fields_1d(*a, n, P, *push, 1 / C2, pusher, True)
    K.gather_push_1d(*b, n, 0., dz, NZ, True, np.ascontiguousarray(F[:, :, 0]), source, phi[:, 0].copy(), hz,
                     *(np.ascontiguousarray(yee[k][:, 0]) for k in (0, 1, 2, 4, 5)), *push, 1 / C2, pusher)
    for x, v in zip(b, a):
        np.testing.assert_allclose(x, v, rtol=1e-9, atol=1e-12 * np.abs(v).max())


def test_filter_removes_the_grid_mode_and_keeps_a_constant():
    i, j = np.indices((9, 8))
    np.testing.assert_allclose(binomial_filter(np.full((9, 8), 2.0), 2), 2.0)
    assert np.abs(binomial_filter((-1.0) ** (i + j), 1)[1:-1, 1:-1]).max() == 0.0


def test_graded_axis_maps_there_and_back():
    from picstudio.mesh.grid import Grid
    nodes = np.cumsum(np.r_[0.0, 1.1 ** np.arange(20)])
    g = Grid("1D-Z", 0, nodes[-1], 20, z_nodes=nodes)
    x = np.linspace(-0.5, nodes[-1] + 0.5, 2000)
    logical = g.lz(x)
    np.testing.assert_allclose(logical, np.r_[g.lz(x[:400]), g.lz(x[400:800]), g.lz(x[800:1200]),
                                              g.lz(x[1200:1600]), g.lz(x[1600:])], atol=1e-12)
    np.testing.assert_allclose(g.pz(logical), x, atol=1e-11)


@pytest.mark.parametrize("example", ["relativistic_diode_rz_em", "planar_magnetron_em"])
def test_electrode_clamp_ignores_the_common_potential(example):
    """Where all electrodes can shift together without a field, the capacitance matrix is singular.
    Its round-off eigenvalue must not be inverted, or the clamp feeds noise into the fields."""
    root = os.path.join(os.path.dirname(__file__), "..", "examples")
    model = M.load(os.path.join(root, example + ".pic.json"))
    model["simulation"]["em_conductors"] = "held at their potentials"
    sim = Simulation(model, write_output=False, log=lambda *a: None)
    c = sim.circuit
    largest = np.linalg.eigvalsh(c.C).max()
    assert np.abs(c.Cinv).max() < 1e3 / largest
    charge = np.zeros(c.nk)
    charge[-1] = 1e-9
    charge[0] = -1e-9
    assert np.allclose(c.C @ (c.Cinv @ charge), charge, atol=1e-18)
