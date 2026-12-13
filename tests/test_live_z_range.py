"""The live field view keeps its own z crop across refreshes and selections."""
import numpy as np
from PySide6.QtWidgets import QApplication

from picstudio.gui.results import LivePanel


def test_first_live_contour_z_range_is_independent():
    app = QApplication.instance() or QApplication([])
    panel = LivePanel()
    z = np.linspace(0, .004, 41)
    y = np.linspace(0, .001, 11)
    field = np.sin(2 * np.pi * z[:, None] / .001) * np.cos(np.pi * y[None, :] / .001)
    data = {"geometry": "2D-ZY", "z": z, "y": y, "Bx": field,
            "Ez": field * 1e5, "t": 1e-9, "history_columns": []}
    panel.update_from(data)
    assert panel.plot.axes[2].get_title().startswith("Ez")  # field-only layout stays intact
    panel.z_min_edit.setText(".001")
    panel.z_max_edit.setText(".003")
    panel._apply_z_range()
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (.001, .003))
    np.testing.assert_allclose(panel.plot.axes[2].get_xlim(), (0, .004))
    panel.qty.setCurrentText("Ez")
    panel.update_from({**data, "t": 1.1e-9})
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (.001, .003))
    particles = {"beam__z": np.linspace(.001, .003, 8),
                 "beam__y": np.full(8, .0005),
                 "beam__u0": np.full(8, 1e8),
                 "beam__u1": np.zeros(8), "beam__u2": np.zeros(8)}
    panel.update_from({**data, **particles, "t": 1.2e-9})
    assert panel.plot.axes[2].get_title() == "Particles"
    np.testing.assert_allclose(panel.plot.axes[2].get_xlim(), (0, .004))
    panel.z_min_edit.setText(".004")
    panel._apply_z_range()  # invalid range keeps the last valid view
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (.001, .003))
    panel._auto_z_range()
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (0, .004))
    panel.close()
