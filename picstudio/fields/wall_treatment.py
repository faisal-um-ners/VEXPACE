"""Wall treatment of the planar electromagnetic solver: selection, model checks and preview.

``simulation.wall_treatment`` chooses how metal walls meet the Yee grid.  The GUI offers two:

staircase                 the original solver (default): cells are metal or vacuum
conformal                 cut cells; ``resolve`` picks the solver that fits the geometry

``resolve`` returns ``conformal`` for an open structure (rectangles / polygons, SIBC), and for a
vacuum region inside a metal block ``conformal cavity`` (convex) or ``conformal grating cavity``
(grooved floor, flat ceiling).  Those two names, and ``aligned`` (stair-step fields, particles stop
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
    """The treatment that applies to this model (the selector exists for planar EM only)."""
    sim = model["simulation"]
    if sim["solver"] != "electromagnetic" or sim["geometry"] != "2D-ZY":
        return "staircase"
    return sim.get("wall_treatment", "staircase")


def resolve(model, ev):
    """``active``, with 'conformal' turned into the cut-cell solver that fits the geometry."""
    kind = active(model)
    cavity = next((o for o in model["objects"] if o["material"] == "vacuum"), None)
    if kind != "conformal" or cavity is None:
        return kind
    if cavity["shape"] == "polygon":
        from ..geometry.shapes import parse_points
        p = parse_points(cavity["points"], ev)
        side = np.roll(p, -1, axis=0) - p
        after = np.roll(side, -1, axis=0)
        turn = side[:, 0] * after[:, 1] - side[:, 1] * after[:, 0]
        small = 1e-9 * np.abs(turn).max()
        if (turn > small).any() and (turn < -small).any():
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
    if sim.get("em_conductors") != "pec only":
        out.append("set EM conductor / bias model to 'No voltage (PEC only)'.")
    if sim.get("em_coupling", "legacy") != "legacy":
        out.append("set EM particle-field coupling to 'Legacy explicit'.")
    if model["diagnostics"].get("energy_enabled", False):
        out.append("switch off the energy diagnostics.")
    if any(s.get("see_enabled", False) for s in list(sides.values()) + objects):
        out.append("secondary electron emission is not available; use the stair-step walls for it.")
    if model["parallel"].get("mode") == "mpi":
        out.append("it runs in a single process; set Parallel mode to threads or serial.")
    if kind in CUT_CELL:
        if sim.get("initial_field") != "none":
            out.append("set Initial self-field to 'none'.")
        if sim.get("smoothing", 0) or sim.get("current_filter", 0):
            out.append("set Binomial smoothing passes and Current filter passes to 0.")
        if sim.get("field_gathering", "auto") not in ("auto", "energy-conserving"):
            out.append("set Field gathering to 'auto' or 'energy-conserving'.")
    if kind in ("aligned", "conformal"):
        for side, b in sides.items():
            if b["particles"] != "absorb" or b["field"] not in ("absorbing", "surface_impedance", "conductor"):
                out.append(f"boundary {side} must absorb particles and be absorbing, conductor or "
                           "surface impedance.")
        if any(e["model"] != "beam" for e in model["emitters"]):
            out.append("only emitters with Emission model 'beam' are supported.")
        if model["sources"] and kind == "conformal":
            out.append("EM sources / ports are not supported.")
    if kind == "aligned" and any(o["material"] not in METALS or o["shape"] != "rectangle" for o in objects):
        out.append("every object must be a conductor or surface-impedance rectangle.")
    if kind == "conformal":
        if not objects or any(o["material"] != "surface_impedance" or o["shape"] not in ("rectangle", "polygon")
                              for o in objects):
            out.append("every object must be a rectangle or polygon of material 'Surface impedance (SIBC)'.")
        else:
            try:
                sigma = np.array([ev.num(o["surface_sigma"]) for o in objects])
                if not np.isfinite(sigma).all() or sigma[0] <= 0 or np.any(sigma != sigma[0]):
                    out.append("all objects need the same positive wall conductivity.")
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


def preview(model, ev):
    """What the solver uses for the walls, for the Geometry view; None for stair-step walls.

    Returns a dict: ``kind``; ``walls``, an (n, 2, 2) array of wall segments (z, y); ``cut``, the vacuum
    polygons of the cut cells; ``smallest``, the smallest open fraction of a cut cell (1 without any).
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
    cut = []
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
        from .open_conformal import OpenConformal2D
        track = OpenConformal2D(g, mats, model["boundaries"], ev.num(model["objects"][0]["surface_sigma"])
                                ).wall_trajectory
        walls = np.array([s for cell in track.walls.values() for s in cell]).reshape(-1, 2, 2)
        size = (1 - 1e-9) * g.dz * g.dy         # full cells with a split side are not cut
        cut = [points for cell, points in track.cut.items() if track.area[cell] < size]
    else:
        from .conformal_cavity import ConformalCavity2D, _wall_lengths
        track = ConformalCavity2D(g, mats, model["boundaries"],
                                  offgrid_grating=kind == "conformal grating cavity").wall_trajectory
        walls = np.stack((track.outline, np.roll(track.outline, -1, axis=0)), axis=1)
        for i, j in zip(*np.nonzero(_wall_lengths(g, track.outline))):
            points, full = track.cell(i, j)
            if len(points) > 2 and not full:
                cut.append(points)
    area = [abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(np.roll(p[:, 0], -1), p[:, 1])) / 2 for p in
            (q - q[0] for q in cut)]
    smallest = min(area) / (g.dz * g.dy) if area else 1.0
    return dict(kind=kind, walls=walls, cut=cut, smallest=float(smallest))
