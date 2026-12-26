"""Experimental planar TM cut-cell cavity with conformal wall collection."""
from __future__ import annotations

from collections import defaultdict
from functools import cached_property

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.ndimage import binary_erosion

from ..constants import c, eps0, mu0
from ..particles.conformal_wall import WallTrajectory
from .fdtd import Yee2D
from .surface_impedance import _WEIGHT, _coefficients


def model_error(model):
    sim = model["simulation"]
    if (sim["geometry"], sim["solver"], sim["em_conductors"]) != (
            "2D-ZY", "electromagnetic", "pec only"):
        return "Conformal TM cavity requires planar electromagnetic PEC-only mode."
    if sim.get("em_coupling", "legacy") != "legacy":
        return "Conformal TM cavity requires the standard staggered field time integrator."
    if any(model[k] for k in ("emitters", "sources", "mesh_refinements")):
        return "Experimental conformal TM cavity supports preloaded particles only."
    if sim.get("field_gathering", "auto") not in ("auto","energy-conserving"):
        return "Conformal TM cavity requires energy-conserving field gathering."
    if sim.get("smoothing", 0) or sim.get("current_filter", 0):
        return "Conformal TM cavity requires unfiltered particle fields and currents."
    if model["diagnostics"].get("energy_enabled", False) or sim.get("initial_field") != "none":
        return "Conformal TM cavity requires no initial potential solve or legacy energy diagnostics."
    objects = model["objects"]
    if (len(objects) != 2 or objects[0]["shape"] != "rectangle"
            or objects[0]["material"] not in ("conductor", "surface_impedance")
            or objects[1]["material"] != "vacuum"
            or objects[1]["shape"] not in ("rectangle", "polygon", "circle")):
        return "Conformal TM cavity requires an enclosing metal rectangle followed by one convex vacuum cavity."
    if any(wall["field"] != "conductor" for wall in model["boundaries"].values()):
        return "Conformal TM cavity requires conductor outer boundaries."
    return None


def _geometry(shape):
    if shape.kind == "circle":
        z, y, radius = shape.p
        center = (z,y)
        angles = 2*np.pi*np.arange(4096)/4096
        vertices = np.array(center) + radius*np.column_stack((np.cos(angles),np.sin(angles)))

        def spans(x, axis):
            half = np.sqrt(np.maximum(radius**2-(x-center[axis])**2,0))
            return center[1-axis]-half, center[1-axis]+half

        return vertices, spans

    vertices = shape.outline()[0][:-1].copy()
    nxt = np.roll(vertices,-1,axis=0)
    if np.sum(vertices[:,0]*nxt[:,1]-nxt[:,0]*vertices[:,1]) < 0:
        vertices = vertices[::-1].copy()
    edges = np.roll(vertices,-1,axis=0)-vertices
    normal = np.column_stack((edges[:,1],-edges[:,0]))
    intercept = np.sum(normal*vertices,axis=1)
    if (np.linalg.norm(edges,axis=1)==0).any() or np.any(
            vertices @ normal.T - intercept > 1e-12*np.linalg.norm(normal,axis=1)):
        raise ValueError("Conformal TM cavity polygon must be convex and have distinct vertices.")

    def spans(x, axis):
        cut = normal[:,1-axis]
        positive = cut>0
        negative = cut<0
        rhs = intercept-x[...,None]*normal[:,axis]
        lo = np.max(rhs[...,negative]/cut[negative],axis=-1)
        hi = np.min(rhs[...,positive]/cut[positive],axis=-1)
        valid = np.all(rhs[...,~(positive|negative)]>=0,axis=-1)
        return np.where(valid,lo,0.),np.where(valid,hi,0.)

    return vertices, spans


def _span(lower, upper, start, stop):
    return np.maximum(np.minimum(upper,stop)-np.maximum(lower,start),0.)


def _mesh(g, shape):
    outline, spans = _geometry(shape)
    if (outline.min(axis=0)<=[g.z_min,g.y_min]).any() or (
            outline.max(axis=0)>=[g.z_max,g.y_max]).any():
        raise ValueError("Conformal cavity must be strictly inside the simulation box.")
    lo, hi = spans(g.y,1)
    l0 = _span(lo[None,:],hi[None,:],g.z[:-1,None],g.z[1:,None])
    lo, hi = spans(g.z,0)
    l1 = _span(lo[:,None],hi[:,None],g.y[:-1],g.y[1:])
    x,w = leggauss(20)
    lo, hi = spans((g.z[1:]+g.z[:-1])[:,None]/2+x*g.dz/2,0)
    area = np.sum(_span(lo[:,:,None],hi[:,:,None],g.y[:-1],g.y[1:])*w[None,:,None],
                  axis=1)*g.dz/2
    return area, _wall_lengths(g, outline), l0, l1


def _wall_lengths(g, outline):
    wall = np.zeros((g.nz,g.ny))
    for start,stop in zip(outline,np.roll(outline,-1,axis=0)):
        delta = stop-start
        cuts = [np.array([0.,1.])]
        for axis, grid in enumerate((g.z,g.y)):
            if delta[axis]!=0:
                t = (grid-start[axis])/delta[axis]
                cuts.append(t[(t>0)&(t<1)])
        t = np.unique(np.concatenate(cuts))
        m = start + (t[1:]+t[:-1])[:,None]*delta/2
        i,j = np.searchsorted(g.z,m[:,0])-1,np.searchsorted(g.y,m[:,1])-1
        np.add.at(wall,(i,j),np.diff(t)*np.linalg.norm(delta))
    return wall


def _grating_mesh(grid, trajectory):
    area = np.zeros((grid.nz, grid.ny))
    l0 = np.zeros((grid.nz, grid.ny+1))
    l1 = np.zeros((grid.nz+1, grid.ny))
    for i in range(grid.nz):
        for j in range(grid.ny):
            points,regular = trajectory.cell(i,j)
            if not len(points):
                continue
            area[i,j] = abs(np.sum((points[:,0]-grid.z[i]) *
                                   (np.roll(points[:,1],-1)-np.roll(points[:,1],1))))/2
            if regular:
                # A full cell beside a partly metal grid edge has no node at the end of the opening.
                if (any(0<v<(1-1e-9)*grid.dz for v in l0[i,j:j+2]) or
                        any(0<v<(1-1e-9)*grid.dy for v in l1[i:i+2,j])):
                    raise ValueError("A groove corner lies on a grid line inside a cell; "
                                     "shift the mesh or the profile slightly.")
                l0[i,j:j+2] = grid.dz
                l1[i:i+2,j] = grid.dy
                continue
            for axis, faces, apertures in ((1, grid.y[j:j+2], l0[i,j:j+2]),
                                           (0, grid.z[i:i+2], l1[i:i+2,j])):
                for index,face in enumerate(faces):
                    edges = []
                    for a,b in zip(points,np.roll(points,-1,axis=0)):
                        if max(abs(a[axis]-face),abs(b[axis]-face)) < 1e-13:
                            lo,hi = sorted((a[1-axis],b[1-axis]))
                            if hi-lo > 1e-13:
                                edges.append((lo,hi))
                    if not edges:
                        continue
                    edges.sort()
                    if any(right+1e-13 < left for (_,right),(left,_) in zip(edges,edges[1:])):
                        raise ValueError("Off-grid grating has multiple apertures on one Yee edge.")
                    length = edges[-1][1]-edges[0][0]
                    previous = apertures[index]
                    if previous and abs(previous-length)>1e-13:
                        raise ValueError("Adjacent grating cut cells disagree on their shared aperture.")
                    apertures[index] = length
    return area,_wall_lengths(grid,trajectory.outline),l0,l1


class ConformalCavity2D(Yee2D):
    """TM field solver with merged small cells and a causal impedance wall."""
    def __init__(self, grid, mats, boundaries, conductivity=None, offgrid_grating=False, trajectory=None):
        super().__init__(grid,mats,boundaries)
        self.surface_impedance = None  # suppress legacy staircase wall update
        self.cavity_shape = mats.shapes[1] if trajectory is None else None
        self.collected_surface_charge = defaultdict(float)
        self.wall_current_flux = defaultdict(float)
        self.offgrid_grating = offgrid_grating
        if trajectory is not None:
            self.wall_trajectory = trajectory
            area,wall,l0,l1 = trajectory.area,trajectory.perimeter,trajectory.open_z,trajectory.open_y
        elif offgrid_grating:
            from ..particles.grating_wall import GratingWall
            if self.cavity_shape.kind != "polygon":
                raise ValueError("Off-grid grating requires a vacuum polygon.")
            outline = self.cavity_shape.p.copy()
            # GratingWall expects the lower profile in increasing z order.
            self.wall_trajectory = GratingWall(grid.z,grid.y,outline)
            area,wall,l0,l1 = _grating_mesh(grid,self.wall_trajectory)
        else:
            area,wall,l0,l1 = _mesh(grid,self.cavity_shape)
        active = area>1e-8*grid.dz*grid.dy
        if not active.any() or wall[~active].sum()>1e-3*wall.sum():
            raise ValueError("Conformal cut-cell geometry is unresolved on this mesh.")
        if not np.any(area>=.15*grid.dz*grid.dy):
            raise ValueError("Conformal cavity requires at least one resolved vacuum cell.")

        # Agglomerate small cells into the neighboring resolved cell with
        # greatest open edge length. Interior edges of a merged cell cancel.
        size = grid.dz*grid.dy
        full_cells = np.isclose(area,size,atol=1e-10*size,rtol=0)
        # The Esirkepov trajectory stencil can extend beyond both endpoint cells.
        # Keep two full cells on each side for the one-cell motion bound.
        self.particle_cells = binary_erosion(full_cells,structure=np.ones((5,5)))
        merged = np.arange(area.size).reshape(area.shape)
        for i,j in zip(*np.nonzero(active & (area<.15*size))):
            candidates = [(l,i2,j2) for l,i2,j2 in
                          ((l0[i,j],i,j-1),(l0[i,j+1],i,j+1),
                           (l1[i,j],i-1,j),(l1[i+1,j],i+1,j))
                          if 0<=i2<grid.nz and 0<=j2<grid.ny and area[i2,j2]>=.15*size]
            if candidates and max(candidates)[0]>0:
                _,i2,j2 = max(candidates)
                merged[i,j] = merged[i2,j2]

        _, combined = np.unique(merged[active],return_inverse=True)
        ids = np.full(area.shape,-1)
        ids[active] = combined
        self.active = active
        self.cell_ids = combined
        self.cell_id_grid = ids
        self.area = np.bincount(combined,weights=area[active])
        perim = np.bincount(combined,weights=wall[active])
        self.perimeter = perim
        self.wall_cells = np.flatnonzero(perim) if conductivity is not None else np.empty(0,dtype=int)
        self.wall_rate = (perim[self.wall_cells]/self.area[self.wall_cells] /
                          np.sqrt(mu0*conductivity) if conductivity is not None else np.empty(0))
        self.wall_state = np.zeros((len(_WEIGHT),len(self.wall_cells)))
        self.wall_weights = _WEIGHT[:,None]
        self.wall_e = np.zeros(len(self.area))

        def edges(length,a,b):
            # Retain an internal E edge of a merged cell for the particle
            # current and charge. Its magnetic circulation contributions cancel.
            mask = (a>=0)&(b>=0)&(length>0)
            return mask,a[mask],b[mask],length[mask]

        m0,a0,b0,s0 = edges(l0[:,1:-1],ids[:,1:],ids[:,:-1])
        m1,a1,b1,s1 = edges(l1[1:-1,:],ids[:-1,:],ids[1:,:])
        self.edge0 = np.zeros_like(l0,dtype=bool)
        self.edge1 = np.zeros_like(l1,dtype=bool)
        self.edge0[:,1:-1] = m0
        self.edge1[1:-1,:] = m1
        self.n_e0 = len(s0)
        self.a = np.r_[a0,a1]
        self.b = np.r_[b0,b1]
        length = np.r_[s0,s1]
        self.distance = np.r_[np.full(len(s0),grid.dy),np.full(len(s1),grid.dz)]
        self.electric_area = length*self.distance
        eid = np.arange(len(length))
        self.curl = sparse.csr_matrix((np.r_[length,-length],
                                      (np.r_[self.a,self.b],np.r_[eid,eid])),
                                     shape=(len(self.area),len(length)))
        self.curl.eliminate_zeros()
        active_link = self.a!=self.b
        weights = (length/self.distance)*active_link
        gershgorin = 2*(np.bincount(self.a,weights=weights,minlength=len(self.area))+
                        np.bincount(self.b,weights=weights,minlength=len(self.area)))/self.area
        if not len(length):
            raise ValueError("Conformal cavity has no connected open grid edges.")
        self.dt_limit = 2/(c*np.sqrt(gershgorin.max()))
        self._cell_b = None
        self._initial_area = area[active]

    def half_B(self,dt):
        if dt>self.dt_limit*(1+1e-12):
            raise ValueError("Time step exceeds the conformal cut-cell CFL bound.")
        if self._cell_b is None:
            self._cell_b = (np.bincount(self.cell_ids,weights=self._initial_area*self.B2[self.active]) /
                            self.area)
        h = dt/2
        field = self._cell_b
        b_new = field + h*(self.curl @ np.r_[self.E0[self.edge0],self.E1[self.edge1]])/self.area
        if self.wall_cells.size:
            decay,r = _coefficients(h)
            old = field[self.wall_cells]
            low = self.wall_state
            old_drop = np.sum(self.wall_weights*(old-low),axis=0)
            memory = decay*low +(r-decay)*old
            factor = h*self.wall_rate/2
            b_new[self.wall_cells] = (b_new[self.wall_cells] -
                                     factor*(old_drop-np.sum(self.wall_weights*memory,axis=0))) / (
                                         1+factor*np.sum(self.wall_weights*r,axis=0))
            low[:] = memory +(1-r)*b_new[self.wall_cells]
            self.wall_e[self.wall_cells] = -np.sum(
                self.wall_weights*(b_new[self.wall_cells]-low),axis=0) * self.wall_rate * (
                    self.area[self.wall_cells]/self.perimeter[self.wall_cells])
        self._cell_b = b_new
        self.B2[self.active] = b_new[self.cell_ids]

    @cached_property
    def wall_trajectory(self):
        outline, _ = _geometry(self.cavity_shape)
        return WallTrajectory(self.g.z,self.g.y,outline)

    def interior(self, z, y):
        i = np.floor((z-self.g.z_min)/self.g.dz).astype(int)
        j = np.floor((y-self.g.y_min)/self.g.dy).astype(int)
        inside = (i>=0)&(i<self.g.nz)&(j>=0)&(j<self.g.ny)
        inside[inside] = self.particle_cells[i[inside],j[inside]]
        return inside

    def vacuum(self, z, y):
        """Whether points lie in the vacuum bounded by the exact (not the painted) walls."""
        exact = self.cavity_shape is None or self.offgrid_grating
        return (self.wall_trajectory if exact else self.cavity_shape).contains(z, y)

    def check_particles(self, sp, old=None):
        z,y,u2 = sp.z,sp.y,sp.u2
        if np.any(u2!=0):
            raise ValueError("Conformal TM cavity requires in-plane particle motion.")
        if old is not None and (np.any(abs(z-old[0])>=self.g.dz) or
                                np.any(abs(y-old[1])>=self.g.dy)):
            raise ValueError("Conformal PIC motion exceeded one grid cell in a time step.")
        if old is None and not np.all(self.vacuum(z,y)):
            raise ValueError("Conformal PIC particle starts outside the cavity.")

    def _grid_edge(self,a,b):
        g=self.g
        d=b-a
        if abs(d[1])<2e-13:
            j=int(round((a[1]-g.y_min)/g.dy))
            if abs(a[1]-g.y[j])<2e-13:
                i=int(np.floor(((a[0]+b[0])/2-g.z_min)/g.dz))
                if not self.edge0[i,j]:
                    raise ValueError("Trajectory touched a grid edge with no vacuum neighbor")
                return 0,i,j,float(np.sign(d[0]))
        if abs(d[0])<2e-13:
            i=int(round((a[0]-g.z_min)/g.dz))
            if abs(a[0]-g.z[i])<2e-13:
                j=int(np.floor(((a[1]+b[1])/2-g.y_min)/g.dy))
                if not self.edge1[i,j]:
                    raise ValueError("Trajectory touched a grid edge with no vacuum neighbor")
                return 1,i,j,float(np.sign(d[1]))
        return None

    def edge_voltage(self,a,b,i,j):
        edge=self._grid_edge(a,b)
        length=np.linalg.norm(b-a)
        if edge is not None:
            component,i,j,sign=edge
            return sign*length*(self.E0,self.E1)[component][i,j]
        # The polygon is counterclockwise. The closing fan edge can be reversed.
        midpoint=(a+b)/2
        # Determine the outward side from the nearest actual cavity-wall plane,
        # since the Cartesian cell center can itself be inside the metal.
        tangent = self.wall_trajectory.wall_tangent(midpoint)
        return np.dot(b-a,tangent)*self.wall_e[self.cell_id_grid[i,j]]

    def deposit_cut(self,old,new,charge,Fz,Fy,guard):
        result=self.wall_trajectory.deposit(old,new,charge)
        for (first,last),flux in result["flux"].items():
            if flux==0:
                continue
            a,b=np.array(first)*1e-13,np.array(last)*1e-13
            edge=self._grid_edge(a,b)
            if edge is None:
                self.wall_current_flux[first,last]+=flux
            else:
                component,i,j,sign=edge
                (Fz,Fy)[component][guard+i,guard+j]+=sign*flux
        if result["collected"]:
            for n,q in result["end_charge"].items():
                self.collected_surface_charge[n]+=q
        return result

    def zero_J(self):
        super().zero_J()
        self.particle_current = False

    def set_J(self,Fz,Fy,Q2,G,dt):
        super().set_J(Fz,Fy,Q2,G,dt)
        if (np.any(self.J2) or np.any(self.J0[~self.edge0]) or
                np.any(self.J1[~self.edge1])):
            raise ValueError("Conformal PIC deposition reached an edge absent from the field mesh.")
        self.particle_current = True

    def full_E(self,dt,axis_factor=3.0):
        b = self._cell_b
        change = dt*c*c*(b[self.b]-b[self.a])/self.distance
        self.E0[self.edge0] += change[:self.n_e0]
        self.E1[self.edge1] += change[self.n_e0:]
        if self.particle_current:
            self.E0 -= dt/eps0*self.J0
            self.E1 -= dt/eps0*self.J1

    def energy(self):
        e = np.r_[self.E0[self.edge0],self.E1[self.edge1]]
        if self._cell_b is None:
            b2_integral = np.dot(self._initial_area,self.B2[self.active]**2)
        else:
            b2_integral = np.dot(self.area,self._cell_b**2)
        return float(.5*eps0*np.dot(self.electric_area,e**2)+.5/mu0*b2_integral)
