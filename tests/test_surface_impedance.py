"""Surface impedance boundary and legacy PEC regression checks."""
import numpy as np

from picstudio.constants import mu0
from picstudio.fields.surface_impedance import SurfaceImpedance2D
from picstudio.model import model as M, schema as S


def _model(sigma="5.8e7"):
    m = M.new_model("2D-ZY", "electromagnetic")
    m["simulation"]["em_conductors"] = "pec only"
    m["domain"].update(z_min="0", z_max="1e-3", nz="10", y_min="0", y_max="1e-3", ny="10")
    m["boundaries"]["y_min"].update(field="surface_impedance", surface_sigma=sigma)
    return m


def test_conductivity_is_visible_and_validated():
    field = next(f for f in S.BOUNDARY if f.name == "surface_sigma")
    assert S.is_visible(field, {"field": "surface_impedance"})
    assert not S.is_visible(field, {"field": "conductor"})
    assert not [v for level, v in M.validate(_model("1e6")) if level == "error"]
    assert any("conductivity" in v for level, v in M.validate(_model("-1")) if level == "error")


def test_frequency_response_100_and_200_ghz():
    lam = np.geomspace(2 * np.pi * 1e7, 2 * np.pi * 1e16, 40)
    weights = np.sqrt(lam) * np.log(lam[1] / lam[0]) / np.pi
    for f in (100e9, 200e9):
        s = -2j * np.pi * f
        approx = np.sqrt(mu0 / 5.8e7) * np.sum(weights * s / (s + lam))
        exact = np.sqrt(mu0 / 5.8e7) * np.sqrt(s)
        assert abs(approx / exact - 1) < 0.01
        assert approx.real > 0


def test_selected_wall_gets_tangential_field_and_pec_does_not():
    from picstudio.mesh.grid import Grid, Materials
    from picstudio.fields.fdtd import Yee2D
    from picstudio.expr import Evaluator
    m = _model("1e6")
    g = Grid("2D-ZY", 0, 1e-3, 10, 0, 1e-3, 10)
    mats = Materials(g, [], m["boundaries"], Evaluator({}))
    yee = Yee2D(g, mats, m["boundaries"])
    yee.B2[:] = mu0
    yee.B0[:] = mu0
    yee.surface_impedance.apply(yee, 2e-14)
    assert np.all(yee.E0[:, 0] < 0)  # H_x x inward n_y gives -E_z
    assert np.all(yee.E2[1:-1, 0] > 0)  # H_z gives E_x into the lower wall
    assert np.all(yee.E0[:, -1] == 0)
    m["boundaries"]["z_min"].update(field="surface_impedance", surface_sigma="1e6")
    mats_left = Materials(g, [], m["boundaries"], Evaluator({}))
    yee_left = Yee2D(g, mats_left, m["boundaries"])
    yee_left.B2[:] = mu0
    yee_left.surface_impedance.apply(yee_left, 2e-14)
    assert np.all(yee_left.E1[0, 1:-1] > 0)
    m["boundaries"]["z_min"]["field"] = "conductor"
    m["boundaries"]["y_min"]["field"] = "conductor"
    mats_pec = Materials(g, [], m["boundaries"], Evaluator({}))
    assert Yee2D(g, mats_pec, m["boundaries"]).surface_impedance is None


def test_gui_choice_and_conditional_field():
    from PySide6.QtWidgets import QApplication
    from picstudio.gui.forms import FieldForm
    app = QApplication.instance() or QApplication([])
    m = _model()
    form = FieldForm(S.BOUNDARY, m["boundaries"]["y_min"])
    form.show()
    app.processEvents()
    choice = form.widgets["field"]
    assert choice.currentText() == "Surface impedance (SIBC)"
    assert form.rows["surface_sigma"].isVisibleTo(form)
    assert not form.rows["voltage"].isVisibleTo(form)
    form.close()
