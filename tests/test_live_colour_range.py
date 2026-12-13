"""The live contour colour limits leave geometry and other panels alone."""
import numpy as np
from PySide6.QtWidgets import QApplication

from picstudio.gui.results import LivePanel

_APP = QApplication.instance() or QApplication([])


def test_first_live_contour_colour_range_is_independent():
    panel = LivePanel()
    z = np.linspace(0, .004, 41)
    y = np.linspace(0, .001, 11)
    field = np.sin(2 * np.pi * z[:, None] / .001) * np.cos(np.pi * y[None, :] / .001)
    data = {"geometry": "2D-ZY", "z": z, "y": y, "Bx": field,
            "Ez": field * 1e5, "t": 1e-9, "history_columns": []}
    panel.update_from(data)
    assert panel.plot.axes[2].get_title().startswith("Ez")
    second_clim = panel.plot.axes[2].images[0].get_clim()
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (0, .004))
    panel.colour_min_edit.setText("-.25")
    panel.colour_max_edit.setText(".5")
    panel._apply_colour_range()
    np.testing.assert_allclose(panel.plot.axes[0].images[0].get_clim(), (-.25, .5))
    np.testing.assert_allclose(panel.plot.axes[0].get_xlim(), (0, .004))
    np.testing.assert_allclose(panel.plot.axes[2].images[0].get_clim(), second_clim)
    panel.qty.setCurrentText("Ez")
    panel.update_from({**data, "t": 1.1e-9})
    np.testing.assert_allclose(panel.plot.axes[0].images[0].get_clim(), (-.25, .5))
    particles = {"beam__z": np.linspace(.001, .003, 8),
                 "beam__y": np.full(8, .0005),
                 "beam__u0": np.full(8, 1e8),
                 "beam__u1": np.zeros(8), "beam__u2": np.zeros(8)}
    panel.update_from({**data, **particles, "t": 1.2e-9})
    assert panel.plot.axes[2].get_title() == "Particles"
    np.testing.assert_allclose(panel.plot.axes[2].get_xlim(), (0, .004))
    panel.colour_min_edit.setText("2")
    panel._apply_colour_range()
    np.testing.assert_allclose(panel.plot.axes[0].images[0].get_clim(), (-.25, .5))
    panel._auto_colour_range()
    np.testing.assert_allclose(panel.plot.axes[0].images[0].get_clim(), second_clim)
    panel.close()
