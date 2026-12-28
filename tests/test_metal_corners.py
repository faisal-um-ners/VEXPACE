"""Correction for the field at sharp metal corners: conformal walls against exact L-shaped cavity modes."""
import numpy as np
import pytest

pytest.importorskip("shapely", "2.1")

from scipy import sparse                                        # noqa: E402
from scipy.sparse.linalg import eigsh                           # noqa: E402

from picstudio.fields.metal_corners import edge_ratios, sharp_corners      # noqa: E402
from test_conformal_general import circle, gauss, model, run    # noqa: E402

# M. Dauge, benchmark computations for Maxwell equations: Neumann eigenvalues of the L of three unit squares
EXACT = np.array([1.47562182408, 3.53403136678, 9.86960440109, 9.86960440109, 11.3894793979])
RIDGE = dict(shape="rectangle", material="conductor", z0="1.5e-3", z1="2.5e-3", y0="0", y1="1e-3")


def l_cavity(n, angle, shift):
    p = np.array([(-1, -1), (1, -1), (1, 0), (0, 0), (0, 1), (-1, 1)], float) + shift
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    points = "; ".join(f"{z:.16g},{y:.16g}" for z, y in 2e-3 + p @ turn * 1e-3)
    block = dict(shape="rectangle", material="conductor", z0="-1", z1="1", y0="-1", y1="1")
    return run(model(n=n, loaded=False, objects=[block, dict(shape="polygon", material="vacuum", points=points)]), 0).yee


def eigenvalues(y, ratio):
    n, unit = len(y.a), 1e-3
    k = np.arange(n)
    D = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[k, k], np.r_[y.a, y.b])), shape=(n, len(y.area)))
    K = D.T @ sparse.diags(y.electric_area / y.distance ** 2 / ratio) @ D
    M = sparse.diags(y.area / unit ** 2)
    return np.sort(eigsh(K.tocsc(), k=6, M=M.tocsc(), sigma=-.5, return_eigenvectors=False))[1:]


SHIFTS = [(.013, .031), (.022, -.017), (-.036, .008), (.041, .044)]


@pytest.mark.parametrize("angle, shifts, gain", [(0., [(0., 0.)], 5), (0., SHIFTS, 5), (.2, SHIFTS[:1] + SHIFTS[2:], 5)])
def test_singular_mode_of_an_l_shaped_cavity(angle, shifts, gain):
    """The mode with the corner singularity becomes more accurate; the smooth modes stay as they were."""
    plain, corrected = [], []
    for n, shift in ((n, np.array(v)) for n in (40, 64) for v in shifts):
        y = l_cavity(n, angle, shift)
        assert len(sharp_corners(y.wall_trajectory)) == 1
        plain.append(eigenvalues(y, 1.) / EXACT - 1)
        corrected.append(eigenvalues(y, y.edge_eps) / EXACT - 1)
    size = lambda v: np.sqrt(np.mean(np.square(v), axis=0))      # noqa: E731
    assert size(corrected)[0] < size(plain)[0] / gain
    assert np.all(size(corrected)[1:] < 1.05 * size(plain)[1:] + 1e-4)


@pytest.mark.parametrize("geometry", ["2D-ZY", "2D-RZ"])
def test_gauss_law_and_energy(geometry):
    sim = run(model(geometry, objects=[RIDGE]), 0)
    assert sim.yee.edge_eps.min() < .9
    r0, rho = gauss(sim)
    for _ in range(100):
        sim.step()
    assert np.abs(gauss(sim)[0] - r0).max() < 1e-9 * np.abs(rho).max()
    sim = run(model(geometry, objects=[RIDGE], loaded=False, cfl="0.99"), 0)
    y = sim.yee
    y.B2[y.active] = 1e-3 * np.random.default_rng(1).standard_normal(y.B2.shape)[y.active]
    energy = []
    for k in range(3000):
        sim.step()
        energy.append(y.energy())
    assert max(energy[1500:]) < 1.1 * max(energy[:1500])        # stable next to the time-step limit


def test_where_the_correction_applies():
    corners = lambda *objects, **kw: len(sharp_corners(run(model(     # noqa: E731
        objects=objects, loaded=False, **kw), 0).yee.wall_trajectory))
    assert corners(RIDGE) == 2
    assert corners(circle()) == 0                               # curved walls are smooth
    glass = dict(shape="rectangle", material="dielectric", eps_r="4", z0="2.5e-3", z1="3e-3", y0="0", y1="1e-3")
    assert corners(RIDGE, glass) == 1                           # not where a dielectric touches the corner
    assert corners(dict(RIDGE, z0="2.0e-3", z1="2.05e-3")) == 0     # nor on plates thinner than a cell
    y = run(model(objects=[circle()], loaded=False), 0).yee
    assert np.all(edge_ratios(y) == 1) and y.edge_eps is None
