"""Wall treatment of the planar electromagnetic solver: selection, model checks and preview.

``simulation.wall_treatment`` chooses how metal walls meet the Yee grid.  The GUI offers two:

staircase                 the original solver (default): cells are metal or vacuum
conformal                 cut cells; ``resolve`` picks the solver that fits the geometry

``resolve`` returns ``conformal``, the general solver (any metal, dielectric and vacuum shapes, 2D-ZY
and 2D-RZ), except for one vacuum region inside one metal block with preloaded particles only, which
has the older closed solvers ``conformal cavity`` (convex) and ``conformal grating cavity`` (grooved
floor, flat ceiling).  Those two names, and ``aligned`` (stair-step fields, particles stop
exactly on the cell faces), are also accepted in model files.

The JSON switches ``conformal_cavity`` / ``conformal_open`` / ``conformal_grating`` that came
before the selector are still read; ``migrate`` turns them into the selector value.
"""
from __future__ import annotations

import numpy as np

LABELS = {
    "staircase": "Stair-step (default)",
    "conformal": "Conformal (true wall shape)",
    "aligned": "Grid-aligned (older files)",
    "conformal cavity": "Conformal, closed cavity (older files)",
    "conformal grating cavity": "Conformal, closed grooved cavity (older files)",
}
CHOICES = ("staircase", "conformal")            # offered in the GUI; the others stay valid in files
TREATMENTS = tuple(LABELS)
CUT_CELL = ("conformal", "conformal cavity", "conformal grating cavity")
METALS = ("conductor", "surface_impedance")
OPEN_MATERIALS = METALS + ("vacuum", "dielectric", "absorber", "lossy", "macroscopic")


def migrate(sim, objects):
    """Replace the older JSON switches in ``sim`` (if present, they decide) by ``wall_treatment``."""
    old = [sim.pop(k, None) for k in ("conformal_cavity", "conformal_open", "conformal_grating")]
    if old[0] is None:
        return
    if not old[0]:
        sim["wall_treatment"] = "staircase"
    elif old[1]:
        sim["wall_treatment"] = "conformal"
    elif all(o.get("material", "conductor") in METALS for o in objects):
        sim["wall_treatment"] = "aligned"
    else:
        sim["wall_treatment"] = "conformal grating cavity" if old[2] else "conformal cavity"


def active(model):
    """The treatment that applies to this model (the selector exists for 2D EM only)."""
    sim = model["simulation"]
    kind = sim.get("wall_treatment", "staircase")
    if sim["solver"] != "electromagnetic" or sim["geometry"] not in ("2D-ZY", "2D-RZ"):
        return "staircase"
    if sim["geometry"] == "2D-RZ" and kind != "conformal":
        return "staircase"
    return kind


def resolve(model, ev):
    """``active``, with 'conformal' turned into the cut-cell solver that fits the geometry."""
    kind = active(model)
    cavity = next((o for o in model["objects"] if o["material"] == "vacuum"), None)
    if kind != "conformal" or cavity is None:
        return kind
    from .conformal_cavity import model_error
    if model_error(model):
        return kind
    if cavity["shape"] == "polygon":
        from ..geometry.shapes import parse_points
        p = parse_points(cavity["points"], ev)
        side = np.roll(p, -1, axis=0) - p
        after = np.roll(side, -1, axis=0)
        turn = side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0]
        small = 1e-9 * np.abs(turn).max()
        if (turn > small).any() and (turn < -small).any():
            from ..particles.grating_wall import GratingWall
            try:
                GratingWall(np.array([-np.inf, np.inf]), np.array([-np.inf, np.inf]), p)
            except ValueError:
                return kind
            return "conformal grating cavity"
    return "conformal cavity"


def problems(model, ev):
    """Everything in the settings that the chosen wall treatment cannot run with."""
    kind = resolve(model, ev)
    if kind == "staircase":
        return []
    if kind not in TREATMENTS:
        return [f"unknown wall treatment {kind!r}."]
    sim, objects, sides = model["simulation"], model["objects"], model["boundaries"]
    out = []
    if kind == "conformal":
        if sim.get("em_conductors") == "floating":
            out.append("set EM conductor / bias model to 'No voltage (PEC only)', 'DC bias, RF free' or "
                       "'Held at set voltages'.")
    elif sim.get("em_conductors") != "pec only":
        out.append("set EM conductor / bias model to 'No voltage (PEC only)'.")
    if sim.get("em_coupling", "legacy") != "legacy":
        out.append("set EM particle-field coupling to 'Legacy explicit'.")
    if model["diagnostics"].get("energy_enabled", False):
        out.append("switch off the energy diagnostics.")
    if kind != "conformal" and any(s.get("see_enabled", False) for s in list(sides.values()) + objects):
        out.append("secondary electron emission is not available; use the stair-step walls for it.")
    if model["parallel"].get("mode") == "mpi":
        out.append("it runs in a single process; set Parallel mode to threads or serial.")
    if kind in CUT_CELL:
        if kind != "conformal" and sim.get("initial_field") != "none":
            out.append("set Initial self-field to 'none'.")
        if sim.get("smoothing", 0) or sim.get("current_filter", 0):
            out.append("set Binomial smoothing passes and Current filter passes to 0.")
        if sim.get("field_gathering", "auto") not in ("auto", "energy-conserving"):
            out.append("set Field gathering to 'auto' or 'energy-conserving'.")
    if kind in ("aligned", "conformal"):
        axis = sim["geometry"] == "2D-RZ" and ev.num(model["domain"]["y_min"]) == 0
        for side, b in sides.items():
            if axis and side == "y_min":
                continue
            if sim["geometry"] == "2D-RZ" and b["field"] == "surface_impedance":
                out.append(f"boundary {side}: in RZ, use an object for a surface-impedance wall.")
            if kind == "aligned" and (b["particles"] != "absorb" or
                                      b["field"] not in ("absorbing", "surface_impedance", "conductor")):
                out.append(f"boundary {side} must absorb particles and be absorbing, conductor or "
                           "surface impedance.")
        if kind == "aligned" and any(e["model"] != "beam" for e in model["emitters"]):
            out.append("only emitters with Emission model 'beam' are supported.")
    if kind == "aligned" and any(o["material"] not in METALS or o["shape"] != "rectangle" for o in objects):
        out.append("every object must be a conductor or surface-impedance rectangle.")
    if kind == "conformal":
        if not objects:
            out.append("it needs at least one object.")
        for o in objects:
            name = o.get("name", "object")
            if o["material"] not in OPEN_MATERIALS:
                out.append(f"object '{name}': material '{o['material']}' is not available.")
            if o["material"] == "macroscopic" and sim["geometry"] != "2D-ZY":
                out.append(f"object '{name}': macroscopic materials need the 2D-ZY geometry.")
            if o["material"] == "surface_impedance":
                try:
                    sigma = ev.num(o["surface_sigma"])
                    if not np.isfinite(sigma) or sigma <= 0:
                        out.append(f"object '{name}': the wall conductivity must be positive and finite.")
                except Exception as exc:  # noqa: BLE001 - reported to the user
                    out.append(f"wall conductivity: {exc}")
        try:
            import shapely
            ok = tuple(int(v) for v in shapely.__version__.split(".")[:2]) >= (2, 1)
        except ImportError:
            ok = False
        if not ok:
            out.append('install the geometry package first:  python -m pip install "shapely>=2.1"')
    if kind in ("conformal cavity", "conformal grating cavity"):
        from .conformal_cavity import model_error
        error = model_error(model)
        if error and not out:
            out.append(error)
    return [f"Wall treatment '{LABELS[kind]}': {text}" for text in out]


def metal_outline(solver):
    """True metal shape of a cut-cell solver, for the field plots; {} without Shapely.

    ``wall_points`` and ``wall_rings``: outline rings (z, y) of the metal inside the box and the offsets
    where they start, outer rings counter-clockwise and holes clockwise; ``wall_nodes``: grid nodes inside
    the metal (nodes on a wall excluded)."""
    try:
        import shapely
    except ImportError:                          # the older closed cavities run without it
        return {}
    g, track = solver.g, solver.wall_trajectory
    box = shapely.box(g.z_min, g.y_min, g.z_max, g.y_max)
    metal = getattr(track, "metal", None)
    if metal is None:                            # closed cavity: everything outside the vacuum outline
        metal = shapely.difference(box, shapely.Polygon(track.outline))
    rings = []
    for part in shapely.get_parts(shapely.intersection(metal, box)):
        if part.geom_type == "Polygon" and not part.is_empty:
            part = shapely.orient_polygons(part)
            rings += [np.asarray(r.coords) for r in (part.exterior, *part.interiors)]
    # Nodes on a box side are tested just inside it, where the metal behind them is.
    dz, dy = 1e-6 * g.dz, 1e-6 * g.dy
    Z, Y = np.meshgrid(np.clip(g.z, g.z_min + dz, g.z_max - dz), np.clip(g.y, g.y_min + dy, g.y_max - dy),
                       indexing="ij")
    return dict(wall_points=np.concatenate(rings) if rings else np.zeros((0, 2)),
                wall_rings=np.cumsum([0] + [len(r) for r in rings]),
                wall_nodes=shapely.contains_xy(metal, Z, Y))


def preview(model, ev):
    """What the solver uses for the walls, for the Geometry view; None for stair-step walls.

    Returns a dict: ``kind``; ``walls``, an (n, 2, 2) array of wall segments (z, y); ``cut``, the vacuum
    polygons of the cut cells; ``smallest``, the smallest open fraction of a cut cell (1 without any);
    ``metal``, the ``metal_outline`` of the cut-cell treatments ({} for aligned walls).
    Raises ValueError with the reason if the mesh cannot represent the walls."""
    kind = resolve(model, ev)
    if kind == "staircase":
        return None
    errors = problems(model, ev)
    if errors:
        raise ValueError(errors[0])
    from ..mesh.grid import Materials, grid_from_model
    g = grid_from_model(model, ev)
    mats = Materials(g, model["objects"], model["boundaries"], ev)
    cut, metal_shape = [], {}
    if kind == "aligned":
        from ..particles.aligned_wall import AlignedWall
        metal = np.pad(AlignedWall(g, mats, model).objects >= 0, 1, mode="edge")
        i, j = np.nonzero(metal[1:, 1:-1] != metal[:-1, 1:-1])      # faces normal to z
        k, l = np.nonzero(metal[1:-1, 1:] != metal[1:-1, :-1])      # faces normal to y
        walls = np.concatenate((
            np.stack((np.c_[g.z[i], g.y[j]], np.c_[g.z[i], g.y[j + 1]]), axis=1),
            np.stack((np.c_[g.z[k], g.y[l]], np.c_[g.z[k + 1], g.y[l]]), axis=1)))
    elif kind == "conformal":
        # Building the field solver reports everything that the mesh cannot represent.
        from .open_conformal import from_model
        solver = from_model(g, mats, model["boundaries"], model["objects"], ev)
        track, metal_shape = solver.wall_trajectory, metal_outline(solver)
        walls = np.array([s for cell in track.walls.values() for s in cell]
                         + [s for cell in track.faces.values() for s, _ in cell]).reshape(-1, 2, 2)
        size = (1 - 1e-9) * g.dz * g.dy         # full cells with a split side are not cut
        cut = [points for cell, points in track.cut.items() if track.area[cell] < size]
    else:
        from .conformal_cavity import ConformalCavity2D, _wall_lengths
        solver = ConformalCavity2D(g, mats, model["boundaries"],
                                   offgrid_grating=kind == "conformal grating cavity")
        track, metal_shape = solver.wall_trajectory, metal_outline(solver)
        walls = np.stack((track.outline, np.roll(track.outline, -1, axis=0)), axis=1)
        for i, j in zip(*np.nonzero(_wall_lengths(g, track.outline))):
            points, full = track.cell(i, j)
            if len(points) > 2 and not full:
                cut.append(points)
    area = [abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(np.roll(p[:, 0], -1), p[:, 1])) / 2 for p in
            (q - q[0] for q in cut)]
    smallest = min(area) / (g.dz * g.dy) if area else 1.0
    return dict(kind=kind, walls=walls, cut=cut, smallest=float(smallest), metal=metal_shape)
