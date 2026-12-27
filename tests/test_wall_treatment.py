"""Wall-treatment selector: old switches, model check, geometry view, loading and collection."""
import copy

import numpy as np
import pytest

from picstudio.constants import c, e, me
from picstudio.core.simulation import Simulation
from picstudio.fields import wall_treatment as W
from picstudio.model import model as M, schema as S

SLOPE = "0,0; 400e-6,0; 400e-6,33e-6; 250e-6,33e-6; 220e-6,71e-6; 150e-6,71e-6; 120e-6,33e-6; 0,33e-6"


def open_model(treatment="conformal", shape="polygon"):
    m = M.new_model("2D-ZY", "electromagnetic")
    m["simulation"].update(em_conductors="pec only", initial_field="none", wall_treatment=treatment)
    m["parallel"].update(mode="serial")
    m["domain"].update(z_min="0", z_max="400e-6", nz="40", y_min="0", y_max="200e-6", ny="20")
    m["objects"] = [dict(name="Metal", shape=shape, material="surface_impedance", surface_sigma="5.8e7",
                         points=SLOPE, z0="0", z1="400e-6", y0="0", y1="30e-6", record_current=True)]
    for side in ("z_min", "z_max", "y_max"):
        m["boundaries"][side].update(field="absorbing", particles="absorb")
    m["species"] = [{"name": "electrons", "preset": "electron"}]
    return m


def errors(m):
    return [text for level, text in M.validate(m) if level == "error"]


def test_selector_is_shown_for_2d_em_only():
    field = next(f for f in S.SIMULATION if f.name == "wall_treatment")
    assert field.default == "staircase" and field.choices == ("staircase", "conformal")
    assert set(field.choice_labels) == set(W.TREATMENTS)      # names for values in older files
    assert S.is_visible(field, {"solver": "electromagnetic", "geometry": "2D-ZY"})
    assert S.is_visible(field, {"solver": "electromagnetic", "geometry": "2D-RZ"})
    assert not S.is_visible(field, {"solver": "electromagnetic", "geometry": "1D-Z"})
    assert not S.is_visible(field, {"solver": "electrostatic", "geometry": "2D-ZY"})
    m = open_model()
    m["simulation"]["solver"] = "electrostatic"
    assert W.active(m) == "staircase"


@pytest.mark.parametrize("flags, vacuum, expected", [
    ({"conformal_cavity": True, "conformal_open": True, "conformal_grating": True}, False, "conformal"),
    ({"conformal_cavity": True}, False, "aligned"),
    ({"conformal_cavity": True}, True, "conformal cavity"),
    ({"conformal_cavity": True, "conformal_grating": True}, True, "conformal grating cavity"),
    ({"conformal_cavity": False, "conformal_open": True}, False, "staircase"),
])
def test_older_json_switches_become_the_selector(flags, vacuum, expected):
    m = open_model("conformal")
    m["simulation"].update(flags)
    if vacuum:
        m["objects"].append(dict(name="Cavity", shape="circle", material="vacuum"))
    done = M.complete(m)["simulation"]
    assert done["wall_treatment"] == expected
    assert not any(k.startswith("conformal_") for k in done)
    del m["simulation"]["wall_treatment"]
    assert M.complete(m)["simulation"]["wall_treatment"] == expected


def test_model_check_names_what_to_change():
    pytest.importorskip("shapely", "2.1")
    assert not errors(open_model())
    changes = [("simulation", "em_conductors", "floating", "PEC only"),
               ("simulation", "smoothing", 1, "smoothing"),
               ("parallel", "mode", "mpi", "single process")]
    for section, key, value, text in changes:
        m = open_model()
        m[section][key] = value
        assert any("Wall treatment" in v and text in v for v in errors(m)), key
        with pytest.raises(ValueError, match="Wall treatment"):
            Simulation(m, write_output=False, log=lambda _: None)
    for kind in ("aligned", "conformal"):
        m = open_model(kind, "rectangle")
        m["objects"][0]["see_enabled"] = True
        assert any("secondary electron emission" in v for v in errors(m)) == (kind == "aligned")
    assert any("between Yee grid faces" in v for v in errors(
        dict(open_model("aligned", "rectangle"), domain=dict(open_model()["domain"], ny="21"))))


def test_gpu_setting_falls_back_to_the_cpu():
    pytest.importorskip("shapely", "2.1")
    lines = []
    sim = Simulation(open_model(), backend="gpu", write_output=False, log=lines.append)
    assert sim.gpu is None and any("CPU only" in v for v in lines)


def test_geometry_view_draws_the_solver_walls():
    pytest.importorskip("shapely", "2.1")
    from matplotlib.figure import Figure
    from picstudio.post.plotting import plot_geometry
    m = M.complete(open_model())
    shown = W.preview(m, M.evaluator(m))
    d = np.linalg.norm(shown["walls"][:, 1] - shown["walls"][:, 0], axis=1)
    slopes = 2 * np.hypot(30e-6, 38e-6)
    assert d.sum() == pytest.approx(120e-6 + 70e-6 + 150e-6 + slopes, rel=1e-9)
    assert shown["cut"] and 0 < shown["smallest"] < 1

    def drawn(model, **options):
        ax = Figure().add_subplot()
        plot_geometry(ax, model, **options)
        return ([v.get_gid() for v in ax.collections], [t.get_text() for t in ax.texts],
                [t.get_text() for t in ax.get_legend().get_texts()])
    gids, _, legend = drawn(m)
    assert "vexpace-conformal-walls" in gids and "vexpace-cut-cells" not in gids
    assert "vexpace-cut-cells" in drawn(m, show_mesh=True)[0]
    assert any(f"{len(shown['cut'])} cut cells" in v for v in legend)
    plain = copy.deepcopy(m)
    plain["simulation"]["wall_treatment"] = "staircase"
    assert "vexpace-conformal-walls" not in drawn(plain)[0]
    m["simulation"]["em_conductors"] = "floating"
    assert any("Walls not shown" in v for v in drawn(m)[1])
    gids, _, legend = drawn(open_model("aligned", "rectangle"))
    assert "vexpace-conformal-walls" in gids and "grid-aligned walls" in legend


def test_painted_metal_ends_at_the_conformal_wall():
    pytest.importorskip("shapely", "2.1")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgb
    from matplotlib.figure import Figure
    from picstudio.post.plotting import MAT_COLORS, plot_geometry
    m = M.complete(open_model())
    shown = W.preview(m, M.evaluator(m))
    fig = Figure(figsize=(12, 9), dpi=200)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    plot_geometry(ax, m, painted=True)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[::-1, :, :3] / 255
    wall = max(shown["walls"], key=lambda s: min(abs(s[1] - s[0])))      # a sloped piece
    a, b = ax.transData.transform(wall)
    normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.hypot(*(b - a))
    sides = [pixels[tuple(np.round((a + b) / 2 + s * 5 * normal).astype(int)[::-1])] for s in (1, -1)]
    sides.sort(key=np.sum)
    assert np.allclose(sides[0], to_rgb(MAT_COLORS["conductor"]), atol=0.01)
    assert np.allclose(sides[1], 1)


def test_closed_cavity_preview_matches_the_solver_mesh():
    m = open_model("conformal cavity", "rectangle")
    m["objects"][0].update(y1="200e-6")
    m["objects"].append(dict(name="Cavity", shape="circle", material="vacuum", zc="203e-6", yc="98e-6",
                             radius="71e-6"))
    for b in m["boundaries"].values():
        b["field"] = "conductor"
    m = M.complete(m)
    assert not errors(m)
    shown = W.preview(m, M.evaluator(m))
    length = np.linalg.norm(shown["walls"][:, 1] - shown["walls"][:, 0], axis=1).sum()
    assert length == pytest.approx(2 * np.pi * 71e-6, rel=1e-5)
    assert shown["cut"]


def test_loaded_particles_fill_exactly_the_vacuum_and_run():
    """Painted cells and the true wall differ: particles loaded inside the metal stopped the run."""
    pytest.importorskip("shapely", "2.1")
    m = open_model()
    m["loaders"] = [dict(name="cloud", species="electrons", z0="0", z1="400e-6", y0="0", y1="200e-6",
                         density="1e14", ppc="4", temperature="2000")]
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    beam = sim.species[0]
    assert sim.yee.wall_trajectory.contains(beam.z, beam.y).all()
    vacuum = 400e-6 * 200e-6 - (400e-6 * 33e-6 + 38e-6 * (70e-6 + 130e-6) / 2)
    assert beam.w.sum() == pytest.approx(1e14 * vacuum, rel=0.02)
    start = beam.w.sum()
    for _ in range(25):
        sim.step()
    collected = (sim.coll_side[1:].sum() + sim.coll_obj.sum()) / beam.q
    assert beam.w.sum() + collected == pytest.approx(start, rel=1e-10)


def test_beam_is_collected_on_the_sloped_wall():
    pytest.importorskip("shapely", "2.1")
    m = open_model()
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    beam = sim.species[0]
    gamma = 1 + 50e3 * e / (me * c * c)
    n = 20
    beam.add(np.full(n, 60e-6), np.linspace(37e-6, 68e-6, n), np.full(n, c * np.sqrt(gamma ** 2 - 1)),
             np.zeros(n), np.zeros(n), np.ones(n))
    hits = []
    deposit = sim.yee.deposit_cut

    def record(*args):
        out = deposit(*args)
        if out["collected"]:
            hits.append(out["end"])
        return out
    sim.yee.deposit_cut = record
    for _ in range(80):
        sim.step()
    hits = np.array(hits)
    assert not beam.n and len(hits) == n
    np.testing.assert_allclose(hits[:, 0], 120e-6 + (hits[:, 1] - 33e-6) * 30 / 38, atol=1e-12)
    assert sim.coll_obj[0] == pytest.approx(-n * e, rel=1e-12)


def test_tooth_top_on_a_grid_line_is_metal_up_to_its_corner():
    """The top (y = 70 um) ends inside a cell; its last few um used to be neither wall nor collector."""
    pytest.importorskip("shapely", "2.1")
    m = open_model()
    m["objects"][0]["points"] = ("0,0; 400e-6,0; 400e-6,30e-6; 250e-6,30e-6; 221e-6,70e-6; 153e-6,70e-6; "
                                 "120e-6,30e-6; 0,30e-6")
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    wall = 120e-6 + np.hypot(33e-6, 40e-6) + 68e-6 + np.hypot(29e-6, 40e-6) + 150e-6
    assert sim.yee.wall_trajectory.perimeter.sum() == pytest.approx(wall, rel=1e-9)
    beam = sim.species[0]
    n = 34
    beam.add(np.linspace(154e-6, 220e-6, n), np.full(n, 95e-6), np.zeros(n), np.full(n, -0.4 * c),
             np.zeros(n), np.ones(n))
    for _ in range(20):
        sim.step()
    assert not beam.n
    assert sim.coll_obj[0] == pytest.approx(-n * e, rel=1e-12)
    # The closed-cavity mesh has no node for this corner: Check model must refuse it, not pass it on to Run.
    closed = open_model("conformal grating cavity", "rectangle")
    closed["objects"][0]["y1"] = "200e-6"
    closed["objects"].append(dict(name="Vacuum", shape="polygon", material="vacuum", points=(
        "25e-6,35e-6; 120e-6,35e-6; 153e-6,70e-6; 221e-6,70e-6; 250e-6,35e-6; 375e-6,35e-6; "
        "375e-6,175e-6; 25e-6,175e-6")))
    for b in closed["boundaries"].values():
        b["field"] = "conductor"
    assert any("Wall treatment" in v for v in errors(closed))
    with pytest.raises(ValueError):
        Simulation(closed, backend="cpu", write_output=False, log=lambda _: None)


@pytest.mark.parametrize("pad", ["0", "1e-10", "-1e-10", "5e-10"])
def test_padded_flat_walls_on_grid_lines_are_not_cut(pad):
    """0.1 nm of polygon padding equalled the snap tolerance, so rounding cut the cells beside flat walls."""
    pytest.importorskip("shapely", "2.1")
    m = open_model()
    m["parameters"]["p"] = pad
    m["objects"][0]["points"] = ("0,0; 400e-6,0; 400e-6,30e-6; 240e-6+p,30e-6; 240e-6+p,50e-6; 262e-6,70e-6+p; "
                                 "138e-6,70e-6+p; 160e-6-p,50e-6; 160e-6-p,30e-6; 0,30e-6")
    m = M.complete(m)
    shown = W.preview(m, M.evaluator(m))
    assert len(shown["cut"]) == 8                  # only the cells beside the two sloped sides
    assert all(np.ptp(cell[:, 1]) > 0 and cell[:, 1].max() < 70.1e-6 for cell in shown["cut"])


def test_reentrant_groove_wall_is_complete_and_counted_once():
    """The full cell above an overhanging lip touches metal only through a cut cell."""
    pytest.importorskip("shapely", "2.1")
    for pad in ("0", "1e-10"):
        m = open_model()
        m["parameters"]["p"] = pad
        m["objects"][0]["points"] = ("0,0; 400e-6,0; 400e-6,60e-6+p; 250e-6-10.6e-6-p,60e-6+p; 250e-6-p,42e-6; "
                                     "250e-6-p,20e-6; 190e-6+p,20e-6; 190e-6+p,42e-6; 200.6e-6+p,60e-6+p; 0,60e-6+p")
        sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
        exact = 400e-6 - 38.8e-6 + 60e-6 + 2 * 22e-6 + 2 * np.hypot(10.6e-6, 18e-6)
        assert sim.yee.wall_trajectory.perimeter.sum() == pytest.approx(exact, rel=1e-4)
        beam = sim.species[0]
        z = np.r_[np.linspace(180.5e-6, 199.5e-6, 10), np.linspace(240.5e-6, 259.5e-6, 10)]
        beam.add(z, np.full(20, 85e-6), np.zeros(20), np.full(20, -0.4 * c), np.zeros(20), np.ones(20))
        for _ in range(20):
            sim.step()
        assert not beam.n and sim.coll_obj[0] == pytest.approx(-20 * e, rel=1e-12)


def test_conformal_picks_the_solver_from_the_geometry():
    m = M.complete(open_model())
    ev = M.evaluator(m)
    assert W.resolve(m, ev) == "conformal"
    for b in m["boundaries"].values():
        b.update(field="conductor", particles="absorb")
    m["objects"][0].update(shape="rectangle", y1="200e-6")
    shapes = {"conformal cavity": dict(shape="polygon", points="1e-5,1e-5; 9e-5,1e-5; 8e-5,9e-5; 5e-5,9e-5; 2e-5,9e-5"),
              "conformal grating cavity": dict(shape="polygon", points="1e-5,1e-5; 5e-5,5e-5; 9e-5,1e-5; 9e-5,9e-5; 1e-5,9e-5")}
    for expected, shape in shapes.items():
        for flip in (False, True):
            if flip:
                shape["points"] = ";".join(reversed(shape["points"].split(";")))
            m["objects"] = [m["objects"][0], dict(m["objects"][0], material="vacuum", **shape)]
            # the grooved solver needs a counter-clockwise outline; the general one takes both
            reversed_floor = flip and expected == "conformal grating cavity"
            assert W.resolve(m, ev) == ("conformal" if reversed_floor else expected)
    m["objects"][1]["shape"] = "circle"
    assert W.resolve(m, ev) == "conformal cavity"
    m["objects"].append(dict(m["objects"][1], material="dielectric", radius="1e-5"))
    assert W.resolve(m, ev) == "conformal"          # more than the closed solvers can do
    m["simulation"]["wall_treatment"] = "aligned"
    assert W.resolve(m, ev) == "aligned"


def test_field_plots_end_at_the_true_wall(tmp_path):
    """The map is hidden by the metal shape, not by the painted cells, also for runs saved before that."""
    pytest.importorskip("shapely", "2.1")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from picstudio.post.plotting import field_names, masked_field, plot_field
    from picstudio.post.reader import Results
    m = open_model()
    m["objects"] = [dict(name="Block", shape="rectangle", material="conductor", z0="0", z1="400e-6",
                         y0="0", y1="200e-6"),
                    dict(name="Gap", shape="circle", material="vacuum", zc="200e-6", yc="100e-6",
                         radius="83e-6"),
                    dict(name="Rod", shape="circle", material="conductor", zc="200e-6", yc="100e-6",
                         radius="34e-6")]
    sim = Simulation(m, backend="cpu", write_output=False, log=lambda _: None)
    d = sim.field_snapshot()
    Z, Y = np.meshgrid(d["z"], d["y"], indexing="ij")
    r = np.hypot(Z - 200e-6, Y - 100e-6)
    np.testing.assert_array_equal(d["wall_nodes"], (r < 34e-6) | (r > 83e-6))     # box sides included
    assert not any(k.startswith("wall_") for k in field_names(d))
    d["Ez"] = np.where(d["wall_nodes"], 0.0, 5.0)           # the solver leaves zeros behind the walls
    assert np.nanmin(masked_field(d, "Ez")) == 5

    fig = Figure(figsize=(12, 6), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#00ff00")
    plot_field(ax, d, "Ez", cmap="gray", vlim=(0, 10), aspect="auto")
    ax.set_axis_off()
    ax.patch.set_visible(True)
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[:, :, :3].astype(int)
    ny, nz = rgb.shape[:2]
    z, y = np.meshgrid((np.arange(nz) + .5) / nz * 400e-6, (1 - (np.arange(ny) + .5) / ny) * 200e-6)
    r = np.hypot(z - 200e-6, y - 100e-6)
    gap, metal = (r > 35e-6) & (r < 82e-6), (r < 33e-6) | (r > 84e-6)      # 1 um = 0.1 cell
    assert (abs(rgb[gap] - 127) < 3).all()                  # field up to the wall, without a dip
    assert (rgb[metal] == (0, 255, 0)).all()

    old = {k: v for k, v in d.items() if not k.startswith("wall_")}
    (tmp_path / "fields").mkdir()
    np.savez(tmp_path / "fields" / "field_0000001.npz", **{k: v for k, v in old.items() if v is not None})
    M.save(sim.model, tmp_path / "model.pic.json")
    again = Results(str(tmp_path)).field()
    for k in ("wall_points", "wall_rings", "wall_nodes"):
        np.testing.assert_array_equal(again[k], d[k])
    m["simulation"]["wall_treatment"] = "staircase"
    assert "wall_nodes" not in Simulation(m, backend="cpu", write_output=False,
                                          log=lambda _: None).field_snapshot()
