"""The separable Poisson solver gives the solution of the assembled finite element system."""
import numpy as np
import pytest

from picstudio.constants import eps0
from picstudio.fields.fast_poisson import FastPoisson, _line_matrices
from picstudio.particles.species import _compact


class Box:
    """The few grid attributes the solver reads."""
    dim = 2

    def __init__(self, z, y, rz):
        self.z, self.y, self.rz = z, y, rz


def problem(rz=False, periodic_z=False, graded=False, nz=40, ny=14):
    z, y = np.linspace(0, 2, nz + 1), np.linspace(0, 1, ny + 1)
    if graded:
        z, y = 2 * (z / 2) ** 1.4, y ** 1.3
    Kz, Mz = _line_matrices(z, False, periodic_z)
    Ky, My = _line_matrices(y, rz, False)
    A = eps0 * (np.kron(Kz, My) + np.kron(Mz, Ky))
    free = np.ones((len(Kz), len(Ky)), bool)
    free[:, -1] = False                                    # electrode on the outer side
    if not periodic_z:
        free[0] = free[-1] = False
    return Box(z, y, rz), free, A[np.ix_(free.ravel(), free.ravel())]


@pytest.mark.parametrize("rz", [False, True])
@pytest.mark.parametrize("periodic_z", [False, True])
@pytest.mark.parametrize("graded", [False, True])
def test_matches_dense_solution(rz, periodic_z, graded):
    box, free, A = problem(rz, periodic_z, graded)
    solver = FastPoisson.build(box, free, np.full(5, eps0), A, 10 ** 9, periodic_z)
    assert solver is not None
    b = np.random.default_rng(1).standard_normal(len(A))
    x = np.linalg.solve(A, b)
    assert np.allclose(solver.solve(b), x, rtol=0, atol=1e-10 * np.abs(x).max())


def test_declines_problems_that_do_not_separate():
    box, free, A = problem()
    eps = np.full(5, eps0)
    assert FastPoisson.build(box, free, eps * [1, 1, 1, 1, 2], A, 10 ** 9) is None   # two media
    hole = free.copy()
    hole[20, 5] = False                                                              # inner electrode
    assert FastPoisson.build(box, hole, eps, A, 10 ** 9) is None
    assert FastPoisson.build(box, free, eps, 1.01 * A, 10 ** 9) is None              # another matrix
    assert FastPoisson.build(box, free, eps, A, 10) is None                          # sparse is cheaper


@pytest.mark.parametrize("lost", ["none", "all", "some"])
def test_compaction_keeps_order(lost):
    r = np.random.default_rng(2)
    a = r.random((6, 1000))
    mask = {"none": np.ones(900, bool), "all": np.zeros(900, bool), "some": r.random(900) > 0.3}[lost]
    want = a[:, :900][:, mask]
    n = _compact(mask, 900, tuple(a))
    assert n == mask.sum() and np.array_equal(a[:, :n], want)
