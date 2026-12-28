"""Field singularity at sharp metal corners on a coarse mesh.

Next to a metal corner that points into the vacuum the field grows as r^(a-1), a = pi/beta, where beta > pi is the
vacuum angle.  Within a cell or two of the corner the local field is static: the potential is phi = r^a sin(a t)
(t: angle from one face) and B, which plays the part of the flux function, varies as psi = r^a cos(a t).  The plain
mesh equations take the average of E along a grid edge for its average over the dual face, which is wrong there, and
all resonances of a structure with sharp edges come out too low.  Both averages are known for this field:

    along the edge:       (phi_1 - phi_2) / open length
    over the dual face:   (psi_a - psi_b) / distance between the two cell centres a, b.

Their ratio enters like a relative permittivity of the edge.  Gauss's law, charge conservation and the energy balance
therefore stay exact, and the ratio tends to 1 away from the corner.  No parameter is fitted.

Specific to VEXPACE; effect compared with WarpX in benchmarks/warpx_spr (docs/METHODS.md section 1).
"""
import numpy as np

REACH = 2.0         # cells around a corner
SHARP = 1.1         # vacuum angle / pi from which a corner counts; curved walls are polygons with smaller angles
LIMITS = 0.5, 3.0     # of the ratio; the lower one bounds the time step


def sharp_corners(track):
    """(z, y, direction of the first face, vacuum angle) of the metal corners that point into the vacuum."""
    shapely, g = track.shapely, track.grid
    h = min(g.dz, g.dy)
    reach = REACH * max(g.dz, g.dy)
    found = []
    for part in shapely.get_parts(shapely.simplify(track.metal, track.tol)):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        part = shapely.orient_polygons(part)
        for ring in (part.exterior, *part.interiors):       # metal on the left
            p = np.asarray(ring.coords)[:-1]
            back, ahead = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
            start = np.arctan2(back[:, 1], back[:, 0])
            beta = (np.arctan2(ahead[:, 1], ahead[:, 0]) - start) % (2 * np.pi)
            size = np.minimum(np.hypot(*back.T), np.hypot(*ahead.T))
            for k in np.flatnonzero((beta > SHARP * np.pi) & (size > .999 * h)):
                found.append((*p[k], start[k], beta[k]))
    found = np.array(found).reshape(-1, 4)
    z, y = found[:, 0], found[:, 1]
    # on the box sides and at the axis the local field is a different one
    keep = ((z > g.z_min + h / 2) & (z < g.z_max - h / 2) & (y < g.y_max - h / 2) &
            (y > g.y_min + (reach if g.on_axis else h / 2)))
    # a dielectric or absorber at the corner changes the exponent
    other = shapely.union_all(list(track.volumes.values()) + list(track.lossy.values()))
    if not other.is_empty:
        keep &= shapely.distance(shapely.points(z, y), other) > reach
    return found[keep]


def edge_ratios(solver):
    """Dual-face average / edge average of E for every edge between two cells (1 away from corners)."""
    g, track = solver.g, solver.wall_trajectory
    shapely = track.shapely
    i0, j0 = np.nonzero(solver.b_edge0)
    i1, j1 = np.nonzero(solver.b_edge1)
    start = np.r_[np.c_[g.z_min + i0 * g.dz, g.y_min + j0 * g.dy], np.c_[g.z_min + i1 * g.dz, g.y_min + j1 * g.dy]]
    step = np.zeros_like(start)
    step[:len(i0), 0], step[len(i0):, 1] = g.dz, g.dy
    middle = start + step / 2
    ratio = np.ones(len(start))
    corners = sharp_corners(track)
    if not len(corners):
        return ratio
    from scipy.spatial import cKDTree
    cell = np.array([g.dz, g.dy])
    near, which = cKDTree(corners[:, :2] / cell).query(middle / cell, p=np.inf, distance_upper_bound=REACH)
    use = np.flatnonzero(np.isfinite(near) & (solver.a != solver.b))
    if not len(use):
        return ratio
    # centres of the vacuum of the (merged) cells
    i, j = np.nonzero(solver.active)
    centre = np.c_[g.z_min + (i + .5) * g.dz, g.y_min + (j + .5) * g.dy]
    needed = np.isin(solver.cell_ids, np.r_[solver.a[use], solver.b[use]])
    for k in np.flatnonzero(needed & (solver._initial_area < (1 - 1e-9) * g.dz * g.dy)):
        points = track.cut.get((i[k], j[k]))
        if points is not None:
            q = shapely.centroid(shapely.Polygon(points))
            centre[k] = q.x, q.y
    centre = np.stack([np.bincount(solver.cell_ids, weights=solver._initial_area * centre[:, k]) / solver.area
                       for k in (0, 1)], axis=1)
    z, y, first, beta = corners[which[use]].T
    power = np.pi / beta

    def polar(p):
        d = p - np.c_[z, y]
        t = (np.arctan2(d[:, 1], d[:, 0]) - first) % (2 * np.pi)
        inside = t > beta                                   # a point in the metal goes to the nearer face
        t = np.where(inside, np.where(t - beta < 2 * np.pi - t, beta, 0.), t)
        return np.hypot(*d.T) ** power, power * t
    r1, t1 = polar(start[use])
    r2, t2 = polar(start[use] + step[use])
    ra, ta = polar(centre[solver.a[use]])
    rb, tb = polar(centre[solver.b[use]])
    along = abs(r1 * np.sin(t1) - r2 * np.sin(t2)) * solver.distance[use] / solver.electric_area[use]
    across = abs(ra * np.cos(ta) - rb * np.cos(tb)) / solver.distance[use]
    size = power * np.maximum(np.linalg.norm(middle[use] - np.c_[z, y], axis=1), min(g.dz, g.dy) / 2) ** (power - 1)
    good = np.minimum(along, across) > .1 * size            # skip edges that this field hardly touches
    ratio[use[good]] = np.clip(across[good] / along[good], *LIMITS)
    return ratio
