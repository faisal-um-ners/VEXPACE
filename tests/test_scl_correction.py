"""Near-cathode correction of space-charge-limited emission."""
import numpy as np
import pytest

from picstudio import constants as C
from picstudio.core.simulation import Simulation
from picstudio.model import model as M


def diode(solver, gathering="auto", V=1000.0, **emitter):
    m = M.new_model("1D-Z", solver)
    m["domain"].update(z_min="0", z_max="1e-3", nz="13")
    m["boundaries"]["z_min"].update(field="conductor", voltage="0")
    m["boundaries"]["z_max"].update(field="conductor", voltage=str(V))
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["emitters"] = [dict(name="k", species="e", model="scl", z0="0", particles_per_cell="8", **emitter)]
    m["simulation"].update(t_end="0.6e-9", field_gathering=gathering)
    m["diagnostics"].update(history_every="1", field_every="1000000", particle_every="1000000")
    return m


def current(m, out):
    sim = Simulation(m, out_dir=str(out), log=lambda _: None)
    sim.run()
    H, c = sim.history_array()
    J = -H[len(H) // 2:, c.index("I_z_max")].mean()
    return J / (4 * C.eps0 / 9 * np.sqrt(2 * C.e / C.me) * 1000 ** 1.5 / 1e-6)


@pytest.mark.parametrize("solver", ["electrostatic", "electromagnetic"])
@pytest.mark.parametrize("gathering", ["energy-conserving", "momentum-conserving"])
def test_current_on_13_cells(solver, gathering, tmp_path):
    off = current(diode(solver, gathering), tmp_path / "a")
    on = current(diode(solver, gathering, near_cathode_correction=True), tmp_path / "b")
    assert off > 1.05
    assert abs(on - 1) < 0.03


def test_off_is_the_default(tmp_path):
    assert current(diode("electrostatic"), tmp_path / "a") == current(
        diode("electrostatic", near_cathode_correction=False), tmp_path / "b")


def block_model(shape, gathering="auto", solver="electromagnetic", walls="staircase"):
    m = M.new_model("2D-ZY", solver)
    m["domain"].update(z_min="0", z_max="1e-3", nz="20", y_min="0", y_max="1e-3", ny="20")
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["objects"] = [dict(name="cathode", material="conductor", **shape)]
    m["emitters"] = [dict(name="k", species="e", model="scl", surface="object", object="cathode",
                          near_cathode_correction=True)]
    m["simulation"].update(field_gathering=gathering, wall_treatment=walls, n_steps="1")
    return Simulation(m, write_output=False, log=lambda _: None)


FLAT = dict(shape="rectangle", z0="0.3e-3", z1="0.6e-3", y0="0.3e-3", y1="0.6e-3")
SQUARE = dict(shape="polygon", points="0.3e-3,0.3e-3; 0.6e-3,0.3e-3; 0.6e-3,0.6e-3; 0.3e-3,0.6e-3")
TILTED = dict(shape="polygon", points="0.3e-3,0.3e-3; 0.6e-3,0.35e-3; 0.6e-3,0.6e-3; 0.3e-3,0.6e-3")
ROUND = dict(shape="circle", zc="0.5e-3", yc="0.5e-3", radius="0.2e-3")


@pytest.mark.parametrize("walls", ["staircase", "conformal"])
def test_supported_surfaces(walls):
    block_model(FLAT, walls=walls).step()
    block_model(SQUARE, walls=walls).step()
    for shape in (ROUND, TILTED):
        if walls == "conformal":
            block_model(shape, walls=walls).step()
        else:
            with pytest.raises(ValueError, match="Conformal"):
                block_model(shape, walls=walls)


def test_inner_cathode_needs_energy_conserving_gathering():
    with pytest.raises(ValueError, match="energy-conserving"):
        block_model(FLAT, solver="electrostatic")
    block_model(FLAT, "energy-conserving", "electrostatic").step()


@pytest.mark.parametrize("part", [0.5, 0.1, 0.02])
def test_current_does_not_depend_on_where_the_wall_cuts_a_cell(part):
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
    from bench_scl_correction import conformal
    assert abs(conformal(13, part, True) - 1) < 0.02
