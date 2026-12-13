"""GPU backend: every CUDA kernel against its CPU twin, and whole runs CPU vs GPU.

Runs on a real NVIDIA GPU, or anywhere with numba's CUDA simulator:

    NUMBA_ENABLE_CUDASIM=1 python -m pytest -q tests/test_gpu_backend.py

Skipped when neither is available (e.g. macOS), so the CPU test suite is unaffected.
Agreement is checked to round-off: atomic deposits and fastmath on the CPU change
the order of floating-point operations, never the algorithm.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from picstudio import gpu  # noqa: E402

ok, why = gpu.probe()
pytestmark = pytest.mark.skipif(not ok, reason=f"no CUDA GPU or simulator: {why}")

RTOL = 1e-11


def close(a, b, rtol=RTOL):
    a, b = np.asarray(a), np.asarray(b)
    scale = max(np.abs(b).max(), 1e-300)
    assert a.shape == b.shape
    err = np.abs(a - b).max() / scale
    assert err < rtol, f"relative error {err:.3e}"


@pytest.fixture(scope="module")
def be():
    from picstudio.gpu.backend import GPUBackend
    return GPUBackend()


def _particles(rng, n, nz, ny, zmin=0.0, ymin=0.0, dz=1e-4, dy=2e-4):
    z = zmin + rng.uniform(0.2, nz - 0.2, n) * dz
    y = ymin + rng.uniform(0.2, ny - 0.2, n) * dy
    u = rng.normal(0, 3e7, (3, n))
    w = rng.uniform(0.5, 2.0, n)
    return z, y, u, w


def test_gather_and_push(be):
    from picstudio.particles import kernels as K
    rng = np.random.default_rng(1)
    nz, ny, n = 12, 9, 300
    F = rng.normal(size=(6, nz + 1, ny + 1))
    zl = rng.uniform(0, nz, n)
    yl = rng.uniform(0, ny, n)
    E = [rng.normal(size=s) for s in ((nz, ny + 1), (nz + 1, ny), (nz + 1, ny + 1),
                                       (nz + 1, ny), (nz, ny + 1), (nz, ny))]
    P = np.empty((6, n))
    K.gather_nodal_2d(F, zl, yl, n, nz, ny, P)
    K.gather_ec_yee_2d(*E, zl, yl, n, nz, ny, P)
    Pg = be.gather(2, F, zl, yl, n, nz, ny, ("yee",) + tuple(E))
    close(Pg, P)
    phi = rng.normal(size=(nz + 1, ny + 1))
    hz, hy = np.full(nz, 0.1), np.full(ny, 0.2)
    P = np.empty((6, n))
    K.gather_nodal_2d(F, zl, yl, n, nz, ny, P)
    K.gather_ec_es_2d(phi, zl, yl, hz, hy, n, nz, ny, P)
    close(be.gather(2, F, zl, yl, n, nz, ny, ("es", phi, hz, hy)), P)
    # 1D
    F1 = rng.normal(size=(6, nz + 1))
    P = np.empty((6, n))
    K.gather_nodal_1d(F1, zl, n, nz, P)
    K.gather_ec_es_1d(phi[:, 0], zl, hz, n, nz, P)
    close(be.gather(1, F1, zl, zl, n, nz, 0, ("es", phi[:, 0], hz)), P)
    # pushers x geometries x relativistic
    Pf = rng.normal(0, 1e5, (6, n))
    Pf[3:] *= 1e-3
    for pusher in (0, 1, 2):
        for rz in (False, True):
            for ic2 in (0.0, K.INV_C2):
                z, y, u, _ = _particles(rng, n, nz, ny)
                c = [a.copy() for a in (z, y, *u)]
                g = [a.copy() for a in (z, y, *u)]
                K.push_fields_2d(*c, n, Pf, -1.7e11, 1e-12, 1.0 if rz else -1.0, rz, ic2, pusher, True)
                be.push_fields_2d(*g, n, Pf, -1.7e11, 1e-12, 1.0 if rz else -1.0, rz, ic2, pusher, True)
                for a, b in zip(g, c):
                    close(a, b, 1e-13)
                c1 = [a.copy() for a in (z, *u)]
                g1 = [a.copy() for a in (z, *u)]
                K.push_fields_1d(*c1, n, Pf, -1.7e11, 1e-12, -1.0, ic2, pusher, True)
                be.push_fields_1d(*g1, n, Pf, -1.7e11, 1e-12, -1.0, ic2, pusher, True)
                for a, b in zip(g1, c1):
                    close(a, b, 1e-13)


def test_deposits(be):
    from picstudio.particles import kernels as K
    rng = np.random.default_rng(2)
    nz, ny, n, G = 10, 8, 500, 3
    dz, dy = 1e-4, 2e-4
    z, y, u, w = _particles(rng, n, nz, ny, dz=dz, dy=dy)
    close(be.deposit_2d(z, y, w, n, -1e-15, 0, 0, dz, dy, nz, ny),
          K.deposit_2d(z, y, w, n, -1e-15, 0, 0, dz, dy, nz, ny, 2))
    close(be.deposit_1d(z, w, n, -1e-15, 0, dz, nz), K.deposit_1d(z, w, n, -1e-15, 0, dz, nz, 2))
    zn = z + rng.uniform(-0.4, 0.4, n) * dz
    yn = y + rng.uniform(-0.4, 0.4, n) * dy
    NZ, NY = nz + 1 + 2 * G, ny + 1 + 2 * G
    for rel in (False, True):
        c = K.esirkepov_2d(z, y, zn, yn, *u, w, n, -1e-15, 0, 0, dz, dy, NZ, NY, G, 2, rel)
        g = be.esirkepov_2d(z, y, zn, yn, *u, w, n, -1e-15, 0, 0, dz, dy, NZ, NY, G, 2, rel)
        for a, b in zip(g, c):
            close(a, b)
        c = K.esirkepov_1d(z, zn, *u, w, n, -1e-15, 0, dz, NZ, G, 2, rel)
        g = be.esirkepov_1d(z, zn, *u, w, n, -1e-15, 0, dz, NZ, G, 2, rel)
        for a, b in zip(g, c):
            close(a, b)


def _yee_pair(geometry, bnd_update, objects=()):
    from picstudio.expr import Evaluator
    from picstudio.fields.fdtd import Yee2D
    from picstudio.gpu.fdtd import GPUYee2D
    from picstudio.mesh.grid import Grid, Materials
    from picstudio.model import model as M
    m = M.new_model(geometry, "electromagnetic")
    for side, upd in bnd_update.items():
        m["boundaries"][side].update(upd)
    g = Grid(geometry, 0, 1e-3, 14, 0 if geometry == "2D-RZ" else -5e-4, 1e-3, 11)
    mats = Materials(g, list(objects), m["boundaries"], Evaluator({}))
    return Yee2D(g, mats, m["boundaries"]), GPUYee2D(g, mats, m["boundaries"]), g


MACRO = {"name": "slab", "shape": "rectangle", "z0": "3e-4", "z1": "8e-4", "y0": "-5e-4", "y1": "-2e-4",
         "material": "macroscopic", "macro_sigma": "1e5", "eps_r": "2", "mu_r": "3"}
DIEL = {"name": "d", "shape": "rectangle", "z0": "1e-4", "z1": "4e-4", "y0": "0", "y1": "3e-4",
        "material": "dielectric", "eps_r": "4"}


@pytest.mark.parametrize("geometry,bnd,objects", [
    ("2D-ZY", {"y_min": {"field": "surface_impedance", "surface_sigma": "5.8e7"},
               "z_max": {"field": "surface_impedance", "surface_sigma": "1e6"}}, ()),
    ("2D-ZY", {"z_min": {"field": "periodic"}, "z_max": {"field": "periodic"},
               "y_max": {"field": "absorbing", "absorber_cells": "4"}}, (DIEL,)),
    ("2D-ZY", {"y_min": {"field": "neumann"}}, (MACRO,)),
    ("2D-RZ", {}, ()),
])
def test_yee_steps_match(geometry, bnd, objects):
    cpu, dev, g = _yee_pair(geometry, bnd, objects)
    if objects and objects[0]["material"] == "macroscopic":
        assert cpu.macro
    rng = np.random.default_rng(3)
    for name in ("E0", "E1", "E2", "B0", "B1", "B2"):
        v = rng.normal(size=getattr(cpu, name).shape) * (1.0 if name[0] == "E" else 3e-9)
        setattr(cpu, name, v.copy())
        setattr(dev, name, v.copy())
    dt = 0.5 * min(g.dz, g.dy) / 3e8
    F1, F2 = np.zeros((6,) + g.shape), np.zeros((6,) + g.shape)
    for step in range(6):
        for y in (cpu, dev):
            y.zero_J()
            y.J2 += 1e3 * np.sin(step)          # host-side J, as the deposit/sources write it
            y.half_B(dt)
            y.full_E(dt, 3.0)
            y.half_B(dt)
        if step == 3:                            # host write in between, as the circuit clamp does
            cpu.E0 -= 0.1 * cpu.E0
            dev.E0 -= 0.1 * dev.E0
        cpu.nodal(F1)
        dev.nodal(F2)
        close(F2, F1, 1e-10)
    for name in ("E0", "E1", "E2", "B0", "B1", "B2"):
        close(getattr(dev, name), getattr(cpu, name), 1e-10)


EXAMPLES = ["child_langmuir_strip_zy.pic.json", "beam_plasma_1d.pic.json", "planar_magnetron_em.pic.json",
            "relativistic_diode_rz_em.pic.json", "beam_plasma_wakefield_1d.pic.json",
            "spr_planar_copper_sibc_10um.pic.json"]


def _short_run(path, backend, steps, shrink):
    from picstudio.core.simulation import Simulation
    from picstudio.model import model as M
    m = M.load(path)
    if "relativistic_diode_rz" in path:
        # Its "held at their potentials" clamp inverts a near-singular capacitance matrix
        # (|C^-1| ~ 1e25): a 1e-15 change of the Yee field moves the clamp potentials by ~10 %
        # on the CPU alone. Test the RZ EM particle/field path with the PEC-only conductors.
        m["simulation"]["em_conductors"] = "pec only"
    m["simulation"]["n_steps"] = str(steps)
    if shrink:
        m["diagnostics"]["live_every"] = "1000000"
        m["parallel"]["mode"] = "serial"
    s = Simulation(m, write_output=False, log=lambda *_: None, backend=backend)
    for _ in range(steps):
        s.step()
    out = {"F": s.F.copy(), "n": [sp.n for sp in s.species],
           "z": [sp.z.copy() for sp in s.species]}
    return out


@pytest.mark.parametrize("name", EXAMPLES)
def test_whole_run_matches_cpu(name):
    path = os.path.join(ROOT, "examples", name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not in examples")
    sim = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
    steps = 3 if sim else 50
    if sim and "spr" in name:
        pytest.skip("too large for the CUDA simulator; run benchmarks/gpu_validate.py on a GPU")
    a = _short_run(path, "cpu", steps, sim)
    b = _short_run(path, "gpu", steps, sim)
    assert a["n"] == b["n"]
    for za, zb in zip(a["z"], b["z"]):
        if len(za):
            close(zb, za, 1e-9)
    # Fields of a quasi-neutral plasma come from a sum of nearly cancelling charges, so a
    # different summation order (CPU serial vs CPU threaded already gives ~3e-8 here)
    # shows up at ~1e-7 relative.  Anything algorithmic would be O(1).
    close(b["F"], a["F"], 1e-6)
