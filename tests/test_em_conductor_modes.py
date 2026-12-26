"""Regression checks for general electromagnetic conductor/bias choices.

Run: python -m pytest -q tests/test_em_conductor_modes.py

These tests are device-agnostic; they cover the model schema, validation,
existing GUI form integration, and the actual electromagnetic solver modes.
"""
import numpy as np
import pytest

from picstudio.core.simulation import Simulation
from picstudio.model import model as M
from picstudio.model import schema as S


MODES = (
    "held at their potentials",
    "floating",
    "rf-compatible dc bias",
    "pec only",
)


def _field_only_model(mode, voltage="10"):
    m = M.new_model("2D-ZY", "electromagnetic", "EM conductor-mode test")
    m["domain"].update(z_min="0", z_max="0.01", nz="12",
                       y_min="0", y_max="0.005", ny="8")
    m["boundaries"]["y_max"]["voltage"] = str(voltage)
    m["simulation"].update(em_conductors=mode, n_steps="2")
    return m


@pytest.mark.parametrize("mode", MODES)
def test_modes_available_to_schema_and_json(mode, tmp_path):
    opts = {f.name: f for f in S.SIMULATION}
    field = opts["em_conductors"]
    assert mode in field.choice_labels
    assert (mode in field.choices) == (mode != "floating")     # kept for older files only
    assert S.is_visible(field, {"solver": "electromagnetic"})
    assert not S.is_visible(field, {"solver": "electrostatic"})
    model = _field_only_model(mode)
    p = tmp_path / "case.pic.json"
    M.save(model, str(p))
    assert M.load(str(p))["simulation"]["em_conductors"] == mode


def test_legacy_default_is_preserved():
    m = M.new_model("2D-ZY", "electromagnetic")
    assert m["simulation"]["em_conductors"] == "held at their potentials"


def test_static_bias_rejects_time_dependent_voltage():
    m = _field_only_model("rf-compatible dc bias", "100*sin(2*pi*1e9*t)")
    errs = [message for level, message in M.validate(m) if level == "error"]
    assert any("time-independent" in message for message in errs)


def test_static_bias_rejects_time_dependent_voltage_at_runtime():
    from picstudio.core.simulation import Simulation
    m = _field_only_model("rf-compatible dc bias", "100*sin(2*pi*1e9*t)")
    with pytest.raises(ValueError, match="time-independent"):
        Simulation(m, write_output=False, log=lambda _: None)


@pytest.mark.parametrize("mode", MODES)
def test_em_modes_instantiated_and_stepped(mode):
    from picstudio.core.simulation import Simulation
    m = _field_only_model(mode)
    errs = [message for level, message in M.validate(m) if level == "error"]
    assert not errs
    sim = Simulation(m, write_output=False, log=lambda _: None)
    assert (sim.circuit is not None) == (mode == "held at their potentials")
    sim.step()
    assert np.isfinite(sim.yee.energy())


def test_pec_only_ignores_applied_voltage():
    from picstudio.core.simulation import Simulation
    m = _field_only_model("pec only", voltage="100")
    sim = Simulation(m, write_output=False, log=lambda _: None)
    assert np.all(sim.F[:3] == 0.0)
    sim.step()
    assert np.all(sim.F[:3] == 0.0)


def test_prescribed_dc_bias_affects_particle_fields_but_not_yee_state():
    from picstudio.core.simulation import Simulation
    m = _field_only_model("rf-compatible dc bias", voltage="100")
    sim = Simulation(m, write_output=False, log=lambda _: None)
    assert np.max(np.abs(sim.F[:2])) > 0
    assert np.max(np.abs(sim.yee.E0)) == 0.0
    assert np.max(np.abs(sim.yee.E1)) == 0.0
    sim.step()
    assert np.max(np.abs(sim.yee.E0)) == 0.0
    assert np.max(np.abs(sim.yee.E1)) == 0.0


def test_legacy_floating_with_time_dependent_voltage_is_unchanged():
    from picstudio.core.simulation import Simulation
    m = _field_only_model("floating", "100*sin(2*pi*1e9*t)")
    sim = Simulation(m, write_output=False, log=lambda _: None)
    assert sim.circuit is None
    sim.step()
    assert np.isfinite(sim.yee.energy())


@pytest.mark.parametrize("geometry", ["1D-Z", "2D-ZY", "2D-RZ"])
def test_object_electrode_has_the_full_field_at_its_surface(geometry):
    """Plates drawn as objects and plates on the box sides give the same static field, V / d."""
    d, V = 1e-3, 1000.0
    fields = {}
    for kind in ("boundary", "object"):
        m = M.new_model(geometry, "electromagnetic")
        extra = 5 if kind == "object" else 0
        h = d / 20
        m["domain"].update(z_min=repr(-extra * h), z_max=repr(d + extra * h), nz=str(20 + 2 * extra),
                           y_min="0", y_max=repr(4 * h), ny="4")
        if geometry != "1D-Z":
            for side in ("y_min", "y_max"):
                m["boundaries"][side].update(field="neumann", particles="reflect")
            if geometry == "2D-RZ":
                m["boundaries"]["y_min"].update(field="axis")
        for side, v in (("z_min", 0), ("z_max", V)):
            m["boundaries"][side].update(field="conductor", voltage=str(v))
        if kind == "object":
            box = dict(shape="rectangle", material="conductor", y0="-1", y1="1")
            m["objects"] = [dict(box, name="cathode", z0="-1", z1="0", voltage="0"),
                            dict(box, name="anode", z0=repr(d), z1="1", voltage=str(V))]
        sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
        sim.step()
        E = sim.static_E[0]
        fields[kind] = E[extra:extra + 21] if kind == "object" else E
        if kind == "object":
            assert not np.any(E[:extra]) and not np.any(E[extra + 21:])
    np.testing.assert_allclose(fields["object"], -V / d, rtol=1e-9)
    np.testing.assert_allclose(fields["object"], fields["boundary"], rtol=1e-9)


def test_electrode_field_changes_only_electrode_surfaces():
    from picstudio.fields.poisson import electrode_field, gradient_field
    from picstudio.mesh.grid import Grid
    g = Grid("2D-ZY", 0.0, 1.0, 20, 0.0, 1.0, 20)
    phi = np.random.default_rng(1).random(g.shape)
    metal = np.zeros(g.shape, dtype=bool)
    plain = gradient_field(phi, g)
    for a, b in zip(electrode_field(phi, g, metal), plain):
        np.testing.assert_array_equal(a, b)
    metal[8:12, 6:15] = True
    phi[metal] = 3.0
    plain, new = gradient_field(phi, g), electrode_field(phi, g, metal)
    changed = [np.argwhere(a != b) for a, b in zip(new, plain)]
    assert {i for i, _ in changed[0]} == {8, 11} and {j for _, j in changed[1]} == {6, 14}
    assert len(changed[0]) == 2 * 9 and len(changed[1]) == 2 * 4
    assert new[0][8, 10] == pytest.approx((3 * 3.0 - 4 * phi[7, 10] + phi[6, 10]) / (2 * g.dz) * -1)
    # a plate without thickness has a field on both sides: the average is kept
    metal[:] = False
    metal[10, :] = True
    phi[10] = 3.0
    np.testing.assert_array_equal(electrode_field(phi, g, metal)[0], gradient_field(phi, g)[0])
