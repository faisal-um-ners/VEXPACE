"""Spectral power separates radiation frequencies from instantaneous power mixing."""
import numpy as np
import pytest

from picstudio.constants import mu0
from picstudio.diagnostics.spectral_power import flux_bins
from picstudio.model import model as M


def test_fundamental_has_no_second_harmonic_power():
    n = 256
    t = np.arange(n) / n
    z = np.linspace(0, 0.02, 9)
    a = np.cos(2*np.pi*11*t[:, None] - 100*z[None, :])
    trace = np.stack((2*a, 3e-6*a, 0*a, 0*a), axis=-1)
    p = flux_bins(trace, z, "rectangular")
    expected = 2*3e-6*(z[-1]-z[0])/(2*mu0)
    np.testing.assert_allclose(p[11], expected, rtol=1e-13)
    assert abs(p[22]) < expected*1e-25
    # The old P(t) FFT would nevertheless report a second harmonic.
    single_point_p = trace[:, 0, 0]*trace[:, 0, 1]/mu0
    assert np.abs(np.fft.rfft(single_point_p-single_point_p.mean())).argmax() == 22


@pytest.mark.parametrize("window", ["rectangular", "hann"])
@pytest.mark.parametrize("n", [255, 256])
def test_two_harmonics_signed_cross_spectrum_and_parseval(n, window):
    t = np.arange(n)/n
    s = np.array([0., .003, .007, .02])
    u = np.cos(2*np.pi*15*t[:, None]+100*s[None, :])
    v = np.cos(2*np.pi*30*t[:, None]-150*s[None, :])
    # Both polarizations, plus DC offsets that must not contribute.
    trace = np.stack((4+u+.3*v, 2e-6*(u+.3*v),
                      0.5*u, 1e-6*u), axis=-1)
    p = flux_bins(trace, s, window)
    np.testing.assert_allclose(flux_bins(trace, s, window, -1), -p)
    expected1 = (2e-6-.5e-6)*.02/(2*mu0)
    expected2 = .3**2*2e-6*.02/(2*mu0)
    np.testing.assert_allclose(p[13:18].sum(), expected1, rtol=2e-4)
    np.testing.assert_allclose(p[28:33].sum(), expected2, rtol=2e-4)
    dc_removed = trace-trace.mean(axis=0)
    w = np.hanning(n) if window == "hann" else np.ones(n)
    mean_cross = np.average(dc_removed[..., 0]*dc_removed[..., 1] -
                            dc_removed[..., 2]*dc_removed[..., 3],
                            axis=0, weights=w*w)
    from picstudio.compat import trapezoid
    np.testing.assert_allclose(p.sum(), trapezoid(mean_cross, s)/mu0, rtol=1e-13)


def test_nyquist_not_doubled():
    t = np.arange(32)
    a = np.tile((-1.)**t[:, None], (1, 2))
    trace = np.stack((a, 2e-6*a, 0*a, 0*a), axis=-1)
    p = flux_bins(trace, np.array([0., 1.]), "rectangular")
    np.testing.assert_allclose(p[-1], 2e-6/mu0)


def _model(mode="both"):
    m = M.new_model("2D-ZY", "electromagnetic")
    m["domain"].update(z_min="0", z_max=".01", nz="12", y_min="0", y_max=".005", ny="8")
    m["simulation"].update(n_steps="19", em_conductors="pec only")
    m["parallel"].update(mode="serial", backend="cpu")
    m["diagnostics"].update(history_every="1", spectral_every="2", spectral_window="rectangular",
                            field_every="1000", particle_every="1000", live_every="1000")
    m["power_lines"] = [
        dict(name="top", orientation="y", position=".00375", start="0", end=".01",
             mode=mode, spectral_normal="positive"),
        dict(name="left", orientation="z", position=".0025", start="0", end=".005",
             mode=mode, spectral_normal="negative"),
    ]
    return m


def test_schema_legacy_and_invalid():
    m = _model()
    m["power_lines"][0].pop("mode")
    assert M.complete(m)["power_lines"][0]["mode"] == "instantaneous"
    m["diagnostics"]["spectral_every"] = "1.5"
    assert any(l == "error" and "Spectral power" in s for l, s in M.validate(m))
    m["diagnostics"]["spectral_every"] = "2"
    m["simulation"]["solver"] = "electrostatic"
    assert any(l == "error" and "2D-ZY electromagnetic" in s for l, s in M.validate(m))


def test_line_orientation_and_normal():
    from picstudio.diagnostics.spectral_power import _Line
    from picstudio.mesh.grid import Grid
    g = Grid("2D-ZY", 0, .01, 10, 0, .005, 5)
    for orient, sign, expected in [("y", 1, 3e-6*.01/(2*mu0)),
                                    ("z", -1, 2e-6*.005/(2*mu0))]:
        line = _Line(g, dict(name="a", orientation=orient, position=.003,
                             start=0, end=.01 if orient=="y" else .005, sign=sign))
        try:
            for k in range(32):
                v = np.cos(2*np.pi*3*k/32)
                f = np.zeros((6,)+g.shape)
                f[0], f[1], f[5] = 3*v, 2*v, 1e-6*v
                line.sample(f, None)
            p = line.spectrum(32, "rectangular")
            np.testing.assert_allclose(p[3], expected, rtol=1e-13)
        finally:
            line.close()


def test_run_output_passive_and_cadence(tmp_path):
    from picstudio.core.simulation import Simulation
    from picstudio.post.reader import Results
    def run(m, out):
        sim = Simulation(m, out_dir=str(out), log=lambda _: None)
        # Nonzero initial field to ensure passivity is not just a zero-field test.
        sim.yee.E0[3:6, 3:5] = 2000.
        sim._em_fields(0.)
        assert sim.run()
        return sim
    base = run(_model("instantaneous"), tmp_path/"base")
    spec = run(_model("both"), tmp_path/"spectral")
    np.testing.assert_array_equal(base.F, spec.F)
    np.testing.assert_array_equal(base.history_array()[0], spec.history_array()[0])
    result = Results(str(tmp_path/"spectral"))
    d = result.spectral_power()
    assert int(d["n_samples"]) == 10   # steps 0,2,...18, not forced step 19
    np.testing.assert_allclose(d["dt_s"], 2*spec.dt)
    assert d["end_s"] == 18*spec.dt
    assert list(d["names"]) == ["top", "left"]
    assert list(d["normal"]) == [1, -1]
    assert d["power_W_m"].shape == (6, 2)
    np.testing.assert_allclose(d["total_W_m"], d["power_W_m"].sum(axis=1))
    csv = np.loadtxt(tmp_path/"spectral"/"spectral_power.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(csv[:, 1], d["total_W_m"])
    assert all(line.file is None for line in spec.spectral_power.lines)
    # Old files cannot masquerade as a newly calculated spectrum.
    run(_model("instantaneous"), tmp_path/"spectral")
    assert result.spectral_power() is None
    assert not (tmp_path/"spectral"/"spectral_power.csv").exists()


def test_spectral_only_does_not_add_instantaneous_history(tmp_path):
    from picstudio.core.simulation import Simulation
    sim = Simulation(_model("spectral"), out_dir=str(tmp_path), log=lambda _: None)
    assert "P_top" not in sim.history_columns()
    assert sim.run()
    assert (tmp_path/"spectral_power.npz").exists()


def test_gui_controls_and_results(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from picstudio.gui.forms import FieldForm
    from picstudio.gui.results import ResultsPanel
    from picstudio.model import schema as S
    app = QApplication.instance() or QApplication([])
    form = FieldForm(S.POWERLINE, M.complete(_model())["power_lines"][0])
    assert "spectral_normal" in form.widgets
    form.close()
    np.savez(tmp_path/"spectral_power.npz", frequency_Hz=np.arange(4)*1e9,
             power_W_m=np.array([[0., 0.], [1., 2.], [-.2, .1], [0., 0.]]),
             total_W_m=np.array([0., 3., -.1, 0.]), names=np.array(["top", "left"]))
    panel = ResultsPanel()
    panel.load(str(tmp_path))
    panel.kind.setCurrentText("Spectral power")
    assert panel.plot.axes[0].get_ylabel() == "Net outward power (W/m per bin)"
    assert len(panel.plot.axes[0].lines) == 4
    panel.logy.setChecked(True)
    assert panel.plot.axes[0].get_yscale() == "symlog"
    panel.close()
    assert app is not None


@pytest.mark.parametrize("periodic", [False, True])
def test_cpu_line_sampler_matches_existing_nodal_interpolation(periodic):
    from picstudio.diagnostics.spectral_power import _Line
    from picstudio.core.simulation import Simulation
    m = _model("instantaneous")
    if periodic:
        for b in m["boundaries"].values():
            b["field"] = "periodic"
    sim = Simulation(m, write_output=False, log=lambda _: None)
    yee, g = sim.yee, sim.grid
    rng = np.random.default_rng(5)
    for a in (yee.E0, yee.E1, yee.E2, yee.B0, yee.B1, yee.B2):
        a[:] = rng.normal(size=a.shape)
    raw = np.empty_like(sim.F)
    yee.nodal(raw)
    inv = rng.uniform(.5, 1.5, size=g.shape)
    for orient, pos, end in [("z", g.z[0], g.y[-1]), ("z", g.z[-1], g.y[-1]),
                             ("y", g.y[0], g.z[-1]), ("y", g.y[-1], g.z[-1])]:
        spec = dict(name="line", orientation=orient, position=pos, start=0, end=end, sign=1)
        a, b = _Line(g, spec), _Line(g, spec)
        try:
            a.sample_cpu_yee(yee, inv)
            b.sample(raw, inv)
            a.file.seek(0); b.file.seek(0)
            # fdtd_kernels.nodal is compiled with fastmath=True, so LLVM may reorder its 4-term
            # averages for the host CPU; the NumPy line sampler sums in IEEE order. They agree to
            # rounding, not bit for bit, on every CPU.
            np.testing.assert_allclose(np.fromfile(a.file), np.fromfile(b.file), rtol=1e-14, atol=1e-14)
        finally:
            a.close(); b.close()
