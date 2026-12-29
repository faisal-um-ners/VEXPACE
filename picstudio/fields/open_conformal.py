"""Conformal (cut-cell) metal walls for the 2D Yee solver, ZY and RZ.

The TM channel (in-plane E, out-of-plane B) uses the open length of every grid edge and the open area
of every cell; the TE channel keeps the stair-step Yee update.  What is specific to VEXPACE:

* a cut cell with little open area shares its B with a neighbour, so it does not limit the time step,
  and E on the edge between the two is projected so that it still pushes particles correctly;
* the singular field at sharp metal corners is corrected (``metal_corners``);
* walls may have a finite conductivity (surface impedance).

Planar models without periodic or symmetry sides and without magnetic or conducting media use the faster
``conformal_step``; ``half_B``, ``full_E`` and ``set_J`` here are the general update.

Equations and tests: docs/THEORY.md section 5.  Comparison with WarpX: docs/METHODS.md section 6,
benchmarks/warpx_conformal and benchmarks/warpx_spr.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..constants import c, eps0, mu0
from ..particles import cut_kernels
from ..particles.open_cut_geometry import OpenCutGeometry
from ..particles.grating_wall import cross
from . import conformal_step
from . import fdtd_kernels as FK
from .conformal_cavity import ConformalCavity2D
from .fdtd import Yee2D, _Absorber
from .metal_corners import edge_ratios
from .surface_impedance import SurfaceImpedance2D, _coefficients


def from_model(grid, mats, boundaries, objects, ev):
    """The conformal solver of a completed model."""
    materials = [o["material"] for o in objects]
    sigma = [ev.num(o["surface_sigma"]) if o["material"]=="surface_impedance" else np.inf for o in objects]
    return OpenConformal2D(grid,mats,boundaries,sigma,materials)


class _VacuumMaps:
    """Material maps without the volume materials, which this solver averages itself, and in RZ
    without the surface conductivity (the RZ TE channel has perfect walls)."""

    def __init__(self, mats, rz):
        self.__dict__.update(mats.__dict__)
        self.eps_cell = self.mu_cell = np.ones_like(mats.eps_cell)
        self.sigma_cell = self.macro_sigma_cell = np.zeros_like(mats.eps_cell)
        self.macro_cell = np.zeros_like(mats.macro_cell)
        if rz:
            self.surface_sigma_node = np.zeros_like(mats.surface_sigma_node)


class OpenConformal2D(ConformalCavity2D):
    """TM uses the exact wall apertures; TE retains the existing Yee/SIBC update at metal walls.

    ``conductivity``: one value, or one per object (infinite for a perfect conductor).  In RZ the
    cells hold minus B_theta, which obeys the planar equations with r-weighted dual faces."""

    open_conformal = True

    def __init__(self, grid, mats, boundaries, conductivity, materials=None):
        rz = grid.rz
        side = {k:("axis" if rz and grid.on_axis and k=="y_min" else v["field"]) for k,v in boundaries.items()}
        periodic = side["z_min"]=="periodic",side["y_min"]=="periodic"
        trajectory = OpenCutGeometry(grid,mats.shapes,materials,periodic,
                                     [k for k,v in side.items() if v in ("neumann","axis")])
        super().__init__(grid,_VacuumMaps(mats,rz),boundaries,None,True,trajectory)
        self.hand = -1. if rz else 1.
        for name,area in (("z_min",trajectory.area[0,:]),("z_max",trajectory.area[-1,:]),
                          ("y_min",trajectory.area[:,0]),("y_max",trajectory.area[:,-1])):
            if side[name]=="surface_impedance" and np.any(area):
                raise ValueError("Open conformal surface-impedance box faces must be behind the metal.")
        self.te_impedance = None if rz else SurfaceImpedance2D(mats,boundaries)
        self.b_edge0,self.b_edge1 = self.edge0.copy(),self.edge1.copy()     # edges between two cells
        self._box_sides(side,periodic)          # adds the edges on the box sides to edge0, edge1
        self._metric()
        self._media(mats)
        self._sharp_corners()
        self._set_loss(np.broadcast_to(np.asarray(conductivity,dtype=float),(len(mats.shapes),)))
        self._join_small_cells()
        self.dt_limit = min(self.dt_limit,1/(c*np.hypot(1/grid.dz,(1.2105**.5 if rz else 1)/grid.dy)))
        self.dt_limit *= self.slowest
        self._b_rate = np.bincount(
            self.cell_ids,weights=self._initial_area*self.sB2[self.active])/self.area
        self._e_rate = np.r_[self.sE0[self.b_edge0],self.sE1[self.b_edge1]]
        full = np.isclose(trajectory.area,grid.dz*grid.dy,rtol=0,atol=1e-10*grid.dz*grid.dy)
        self.particle_cells = (full & self.edge0[:,:-1] & self.edge0[:,1:] &
                               self.edge1[:-1,:] & self.edge1[1:,:])
        for cell in (*trajectory.cut,*trajectory.faces):    # also full cells beside a partly metal grid edge
            self.particle_cells[cell] = False
        self.particle_current = False
        self._conformal_dt = None
        self.static0 = self.static1 = None      # field of constant electrode voltages on the edges
        self.open_ends = np.array([k in ("z_min","z_max") and periodic[0] or k in ("y_min","y_max") and
                                   periodic[1] for k in ("z_min","z_max","y_min","y_max")])
        self.single_pass = conformal_step.usable(self)      # False: the general update below
        self.tables = cut_kernels.CutTables(trajectory,self.particle_cells,self._side)

    def _box_sides(self, side, periodic):
        """Edges on the box sides that carry a field: rate = c^2 (cb b[below] - ca b[above]) / distance.

        Axis: ca = 4 (3 with the volume correction).  Symmetry plane: the mirrored cell doubles the
        one difference.  Periodic: the cells of both ends."""
        g,track,ids = self.g,self.wall_trajectory,self.cell_id_grid
        rows = []
        for comp,low,high,opened in ((0,"y_min","y_max",track.open_z),(1,"z_min","z_max",track.open_y)):
            line = lambda v,k: v[:,k] if comp==0 else v[k,:]        # noqa: E731
            first,final = line(ids,0),line(ids,-1)
            end = g.ny if comp==0 else g.nz
            cases = ([(0,first,final,1.,1.)] if periodic[1-comp] else
                     [(0,first,None,4. if side[low]=="axis" else 2.,0.)]*(side[low] in ("axis","neumann")) +
                     [(end,None,final,0.,2.)]*(side[high]=="neumann"))
            for face,above,below,ca,cb in cases:
                length = line(opened,face)
                k = np.flatnonzero(length>0)
                a = above[k] if above is not None else below[k]
                b = below[k] if below is not None else a
                # E1 between cells i-1 (first) and i has the opposite curl sign to E0; in the cell
                # numbering of ConformalCavity2D "a" gains +E and "b" gains -E
                if comp==1:
                    a,b,ca,cb = b,a,cb,ca
                i,j = (k,np.full(len(k),face)) if comp==0 else (np.full(len(k),face),k)
                rows.append((np.full(len(k),comp),i,j,a,b,length[k],np.full(len(k),ca),np.full(len(k),cb),
                             np.full(len(k),side[low]=="axis" and comp==0 and face==0)))
        if not rows:
            rows = [tuple(np.empty(0,dtype=int) for _ in range(9))]
        x = [np.concatenate(v) for v in zip(*rows)]
        (self.x_comp,self.x_i,self.x_j,self.x_a,self.x_b),self.x_axis = (v.astype(int) for v in x[:5]),x[8].astype(bool)
        self.x_length,self.x_ca,self.x_cb = (v.astype(float) for v in x[5:8])
        self.x_distance = np.where(self.x_comp==0,g.dy,g.dz)
        m = self.x_comp==0
        self.x0,self.x1 = (self.x_i[m],self.x_j[m]),(self.x_i[~m],self.x_j[~m])
        self.x_order = np.r_[np.flatnonzero(m),np.flatnonzero(~m)]
        self.edge0[self.x0] = True
        self.edge1[self.x1] = True
        self.seam0,self.seam1 = periodic[1],periodic[0]
        if self.seam0:
            self.edge0[:,-1] = self.edge0[:,0]
        if self.seam1:
            self.edge1[-1,:] = self.edge1[0,:]

    def _box_field(self):
        e = np.empty(len(self.x_i))
        m = self.x_comp==0
        e[m],e[~m] = self.E0[self.x0],self.E1[self.x1]
        return e

    def _set_loss(self, sigma):
        """Wall impedance: each piece of wall counts with sqrt(sigma_ref/sigma) of its object."""
        track = self.wall_trajectory
        lossy = sigma[np.isfinite(sigma)]
        self.wall_ratio = np.zeros(len(sigma))
        if len(lossy):
            reference = lossy[0]
            finite = np.isfinite(sigma)
            self.wall_ratio[finite] = np.sqrt(reference/sigma[finite])
        length = self.wall_length = track.perimeter.copy()
        if not np.all(self.wall_ratio==1):
            length[:] = 0.
            for cell,pieces in track.walls.items():
                length[cell] = sum(np.linalg.norm(b-a)*self.wall_ratio[k]
                                   for (a,b),k in zip(pieces,track.wall_owner[cell]))
        self.perimeter = np.bincount(self.cell_ids,weights=length[self.active])
        self.wall_cells = np.flatnonzero(self.perimeter) if len(lossy) else np.empty(0,dtype=int)
        self.wall_rate = (self.perimeter[self.wall_cells]/self.area[self.wall_cells]/
                          np.sqrt(mu0*reference) if len(lossy) else np.empty(0))
        if self.cell_mu is not None:
            self.wall_rate = self.wall_rate/self.cell_mu[self.wall_cells]
        self.wall_state = np.zeros((len(self.wall_weights),len(self.wall_cells)))

    def _join_small_cells(self):
        """Faraday's law inside merged cells.

        A small cut cell shares one B with its neighbour, so the grid edge between them has no curl of
        its own.  B stays equal in both only if circulation / area is equal too: G e = 0, one row per small
        cell.  ``_equalize`` projects E onto that condition, orthogonally in the electric energy.  The
        change M^-1 G^T x is the curl of loop currents x around the cells: it adds no charge at any
        vacuum node, does no net work, and cannot raise the highest frequency (the time step stays)."""
        g,track = self.g,self.wall_trajectory
        shape = self.active.shape
        flat = np.where(self.active,np.arange(self.active.size).reshape(shape),-1)
        i0,j0 = np.nonzero(self.b_edge0)
        i1,j1 = np.nonzero(self.b_edge1)
        upper,lower = np.r_[flat[i0,j0],flat[i1-1,j1]],np.r_[flat[i0,j0-1],flat[i1,j1]]
        length = self.electric_area/self.distance
        # a box-side edge bounds one cell, or the cells at both ends of a periodic axis (as in _box_sides)
        m = self.x_comp==0
        def cells_at(end):
            return np.where(m,flat[np.minimum(self.x_i,g.nz-1),end],flat[end,np.minimum(self.x_j,g.ny-1)])
        near = np.where(np.where(m,self.x_j,self.x_i)==0,cells_at(0),cells_at(-1))
        other = np.where((self.x_ca>0)&(self.x_cb>0),cells_at(-1),near)
        xa,xb = np.where(m,near,other),np.where(m,other,near)
        n = len(length)
        k = np.arange(n)
        xk = n+np.arange(len(self.x_i))
        a,b = self.x_ca>0,self.x_cb>0
        loops = sparse.csr_matrix((np.r_[length,-length,self.x_length[a],-self.x_length[b]],
                                   (np.r_[upper,lower,xa[a],xb[b]],np.r_[k,k,xk[a],xk[b]])),
                                  shape=(flat.size,n+len(self.x_i)))
        cells = flat[self.active]
        area = np.zeros(flat.size)
        area[cells] = self._initial_area
        host = np.full(len(self.area),-1)
        order = np.argsort(self._initial_area,kind="stable")
        host[self.cell_ids[order]] = cells[order]           # the largest cell of every merged group
        small = np.flatnonzero(host[self.cell_ids]!=cells)
        self.join = None
        if not len(small):
            return
        s,h = cells[small],host[self.cell_ids[small]]
        G = sparse.diags(1/area[s])@loops[s]-sparse.diags(1/area[h])@loops[h]
        wall = self.wall_length.ravel()
        around = 2*np.pi if g.rz else 1.
        pick = lambda v0,v1: np.r_[v0[self.b_edge0],v1[self.b_edge1],self._pick(m,v0,v1)]       # noqa: E731
        face = pick(np.broadcast_to(np.asarray(self.Az)[None,:],self.E0.shape),np.asarray(self.Ay))
        weight = eps0*around*face*pick(self.eps0_edge,self.eps1_edge)*np.r_[length,self.x_length]
        back = sparse.diags(1/weight)@G.T
        self.join = (G.tocsr(),back.tocsr(),splu((G@back).tocsc()),self.cell_ids[small],
                     wall[s]/area[s]-wall[h]/area[h])

    def _equalize(self):
        if self.join is None:
            return
        G,back,solver,group,wall = self.join
        m = self.x_comp==0
        e = np.r_[self.E0[self.b_edge0],self.E1[self.b_edge1],self._box_field()]
        e -= back@solver.solve(G@e+wall*self.wall_e[group])
        n = len(e)-len(m)
        self.E0[self.b_edge0],self.E1[self.b_edge1] = e[:self.n_e0],e[self.n_e0:n]
        self.E0[self.x0],self.E1[self.x1] = e[n:][m],e[n:][~m]

    def _metric(self, stiffness=1.):
        """Radial weights of the RZ update, and the time-step limit with the box-side edges."""
        g = self.g
        self.up = self.down = None
        up = down = 1.
        if g.rz:
            row = np.broadcast_to(self.rh,self.active.shape)[self.active]
            radius = np.bincount(self.cell_ids,weights=self._initial_area*row)/self.area
            re = np.r_[self.r[np.nonzero(self.b_edge0)[1]],self.rh[np.nonzero(self.b_edge1)[1]]]
            up,down = self.up,self.down = radius[self.b]/re,radius[self.a]/re
            self.volume_radius,self.edge_radius = 2*np.pi*radius,2*np.pi*re
        if not g.rz and not len(self.x_i) and np.ndim(stiffness)==0:
            return
        weight = stiffness*self.electric_area/self.distance**2*(self.a!=self.b)*(up+down)     # open length / distance
        rows = np.bincount(self.a,weights=weight,minlength=len(self.area))
        rows += np.bincount(self.b,weights=weight,minlength=len(self.area))
        weight = self.x_length/self.x_distance*(self.x_ca+self.x_cb)
        np.add.at(rows,self.x_a[self.x_ca>0],weight[self.x_ca>0])
        np.add.at(rows,self.x_b[self.x_cb>0],weight[self.x_cb>0])
        self.dt_limit = 2/(c*np.sqrt((rows/self.area).max()))

    def _media(self, mats):
        """Edge and cell averages of the volume materials with their true outlines.

        In a box crossed by a surface with normal n, a field component along the direction k is
        tangential to the surface or crosses it: 1/eps = n_k^2 <1/eps> + (1 - n_k^2)/<eps>, and the
        same for mu.  This is exact for surfaces along the grid.  E out of the plane and the in-plane
        TM flux are tangential: <eps>, <mu>.  A conductivity enters to first order in sigma/(w eps),
        sigma = n_k^2 eps^2 <sigma/eps^2> + (1 - n_k^2) <sigma>."""
        track,g = self.wall_trajectory,self.g
        shapely = track.shapely
        self.edge_eps = self.cell_mu = self.edge_sigma = self.x_sigma = None
        self.eps0_edge,self.eps1_edge = np.ones(self.E0.shape),np.ones(self.E1.shape)
        self.slowest = 1.
        # disjoint regions of constant (eps, mu, sigma of a macroscopic object, sigma of a lossy one)
        pieces = [(v,(*mats.media[k],0.)) for k,v in track.volumes.items() if k in mats.media]
        for k,region in track.lossy.items():
            rest,split = region,[]
            for v,p in pieces:
                split += [(shapely.intersection(v,region),(*p[:3],mats.media[k][2])),
                          (shapely.difference(v,region),p)]
                rest = shapely.difference(rest,v)
            pieces = [q for q in split if shapely.area(q[0])>0]+[(rest,(1.,1.,0.,mats.media[k][2]))]
        if not pieces:
            return
        skin = track.metal.buffer(1e-6*min(g.dz,g.dy))

        def surfaces(n):
            """Outlines across which property n jumps: segment tree and n_z^2 of every segment."""
            lines = []
            for value in {p[n] for _,p in pieces}-{1.}:
                edge = shapely.boundary(shapely.union_all([v for v,p in pieces if p[n]==value]))
                for part in shapely.get_parts(shapely.difference(edge,skin)):
                    q = np.asarray(part.coords)
                    lines += [np.stack((q[:-1],q[1:]),axis=1)] if len(q)>1 else []
            ends = np.concatenate(lines) if lines else np.zeros((0,2,2))
            d = ends[:,1]-ends[:,0]
            ends,d = ends[np.any(d!=0,axis=1)],d[np.any(d!=0,axis=1)]
            shapes = shapely.linestrings(ends)
            return shapely.STRtree(shapes),shapes,d[:,1]**2/np.sum(d**2,axis=1)
        outline = surfaces(0),surfaces(1)
        bounds = np.array([v.bounds for v,_ in pieces])
        lo,hi = bounds[:,:2].min(axis=0),bounds[:,2:].max(axis=0)

        def average(shape,offset):
            """Indices, <eps>, <1/eps>, <mu>, <1/mu>, <s>, <s/eps^2> (two sigmas) and n_z^2 for eps, mu."""
            zc,yc = g.z_min+(np.arange(shape[0])+offset[0])*g.dz,g.y_min+(np.arange(shape[1])+offset[1])*g.dy
            i,j = (v.ravel() for v in np.meshgrid(np.flatnonzero((zc>lo[0]-g.dz)&(zc<hi[0]+g.dz)),
                                                  np.flatnonzero((yc>lo[1]-g.dy)&(yc<hi[1]+g.dy)),
                                                  indexing="ij"))
            def boxes(z,y):
                return shapely.box(np.maximum(z-g.dz/2,g.z_min),np.maximum(y-g.dy/2,g.y_min),
                                   np.minimum(z+g.dz/2,g.z_max),np.minimum(y+g.dy/2,g.y_max))
            box = [boxes(zc[i],yc[j])]
            # on a periodic seam the box continues at the other end
            for axis,(index,count,span) in enumerate(((i,g.nz,g.z_max-g.z_min),(j,g.ny,g.y_max-g.y_min))):
                if track.periodic[axis] and offset[axis]==0.:
                    shift = np.where(index==0,span,np.where(index==count,-span,0.))
                    other = boxes(zc[i]+shift,yc[j]) if axis==0 else boxes(zc[i],yc[j]+shift)
                    box.append(np.where(shift!=0,other,shapely.Polygon()))
            area = sum(shapely.area(shapely.difference(b,track.metal)) for b in box)
            keep = area>1e-9*g.dz*g.dy
            i,j,area,box = i[keep],j[keep],area[keep],[b[keep] for b in box]
            mean = np.zeros((8,len(i)))
            mean[:4] = 1.
            for region,(eps,mu,s,loss) in pieces:
                part = sum(shapely.area(shapely.intersection(b,region)) for b in box)/area
                mean += part*np.array([eps-1,1/eps-1,mu-1,1/mu-1,s,s/eps**2,loss,loss/eps**2])[:,None]
            normal = np.zeros((2,len(i)))
            for n,(tree,lines,nz2) in enumerate(outline):
                total,part = np.zeros(len(i)),np.zeros(len(i))
                for b in box:
                    at,line = tree.query(b,predicate="intersects")
                    length = shapely.length(shapely.intersection(b[at],lines[line]))
                    np.add.at(total,at,length)
                    np.add.at(part,at,length*nz2[line])
                normal[n,total>0] = part[total>0]/total[total>0]
            return i,j,mean,normal
        rates,lossy = [],[]
        inverse_mu = [np.ones(self.B0.shape),np.ones(self.B1.shape)]
        for comp,array,offset,eps in ((0,self.E0,(.5,0.),self.eps0_edge),(1,self.E1,(0.,.5),self.eps1_edge)):
            i,j,mean,normal = average(array.shape,offset)
            n2 = normal[0] if comp==0 else 1-normal[0]
            value = 1/(n2*mean[1]+(1-n2)/mean[0])
            eps[i,j] = value
            for column,store in ((4,rates),(6,lossy)):
                rate = np.zeros(array.shape)
                rate[i,j] = (n2*value**2*mean[column+1]+(1-n2)*mean[column])/(eps0*value)
                store.append(rate)
            # the in-plane B on the same points is the other component: By with Ez, Bz with Ey
            n2 = 1-normal[1] if comp==0 else normal[1]
            inverse_mu[1-comp][i,j] = n2*mean[3]+(1-n2)/mean[2]
        i,j,mean,_ = average(self.E2.shape,(0.,0.))
        rate2,loss2 = np.zeros(self.E2.shape),np.zeros(self.E2.shape)
        self.er2 = np.ones(self.E2.shape)
        self.er2[i,j] = mean[0]
        rate2[i,j],loss2[i,j] = mean[4]/(eps0*mean[0]),mean[6]/(eps0*mean[0])
        i,j,mean,_ = average(self.B2.shape,(.5,.5))
        mu = np.ones(self.B2.shape)
        mu[i,j] = mean[2]
        self.sE0,self.sE1,self.sE2 = self.sE0+lossy[0],self.sE1+lossy[1],self.sE2+loss2
        if any(p[1]!=1 or p[2]!=0 for _,p in pieces):       # the TE channel of the macroscopic solver
            self.macro = True
            self.inv_mu = (*inverse_mu,1/mu)
            self.h_work = tuple(np.empty_like(x) for x in (self.B0,self.B1,self.B2))
            self.macro_rates = (*rates,rate2)
            self.edge_sigma = np.r_[rates[0][self.b_edge0],rates[1][self.b_edge1]]
            self.x_sigma = np.where(self.x_comp==0,rates[0][self.x_i,np.minimum(self.x_j,g.ny)],
                                    rates[1][self.x_i,np.minimum(self.x_j,g.ny-1)]) if len(self.x_i) else None
            self.cell_mu = np.bincount(self.cell_ids,weights=self._initial_area*mu[self.active])/self.area
        self.edge_eps = np.r_[self.eps0_edge[self.b_edge0],self.eps1_edge[self.b_edge1]]
        self.slowest = min(1.,np.sqrt(min(p[0] for _,p in pieces)*min(p[1] for _,p in pieces)))

    def _sharp_corners(self):
        """Correct the edges around sharp metal corners (see ``metal_corners``)."""
        ratio = edge_ratios(self)
        if np.all(ratio==1):
            return
        self.eps0_edge[self.b_edge0] *= ratio[:self.n_e0]
        self.eps1_edge[self.b_edge1] *= ratio[self.n_e0:]
        self.edge_eps = np.r_[self.eps0_edge[self.b_edge0],self.eps1_edge[self.b_edge1]]
        self._metric(1/ratio)

    def _side(self,a,b,i,j):
        """Classify one side of a vacuum polygon for the particle kernels."""
        edge = self._grid_edge(a,b)
        if edge is not None:
            k,u,v,sign = edge
            return k,u,v,sign,sign*np.linalg.norm(b-a)
        for (p,q),owner in zip(self.wall_trajectory.walls.get((i,j),()),
                               self.wall_trajectory.wall_owner.get((i,j),())):
            segment = q-p
            if abs(cross(segment,(a+b)/2-p)) < 1e-16:
                return 2,0,0,0.,np.dot(b-a,segment)/np.linalg.norm(segment)*self.wall_ratio[owner]
        return 2,0,0,0.,0.

    def fields_on_edges(self):
        """In-plane E seen by the particles: Maxwell field plus the static electrode field."""
        if self.static0 is None:
            return self.E0,self.E1
        return self.E0+self.static0,self.E1+self.static1

    def gather_near(self,z,y):
        """In-plane E at particles in the cells next to a wall."""
        field,bad = cut_kernels.gather(z,y,*self.tables.grid,self.tables.args,*self.fields_on_edges(),
                                       self.wall_e,self.cell_id_grid)
        if bad:
            raise ValueError(f"{bad} particles have no valid cut-cell field stencil.")
        return field

    def deposit_near(self,zo,yo,z,y,charge,Fz,Fy,guard):
        """Move charges next to a wall; clips z, y at the wall.  Returns (flags, fraction, normals)."""
        t = self.tables
        which,fraction,bad = cut_kernels.deposit(zo,yo,z,y,charge,*t.grid,t.args,t.walls,self.open_ends,
                                                 Fz,Fy,guard)
        if bad:
            raise ValueError(f"{bad} cut-cell trajectories could not be represented on the vacuum polygons.")
        flags = np.where((which<0)&(which>-9),-which,0)
        normals = np.zeros((len(z),2))
        hit = which>=0
        flags[hit] = 10+t.objects[which[hit]]
        normals[hit] = t.normals[which[hit]]
        return flags,fraction,normals

    def check_particles(self, sp, old=None):
        if old is not None and (np.any(abs(sp.z-old[0])>=self.g.dz) or
                                np.any(abs(sp.y-old[1])>=self.g.dy)):
            raise ValueError("Open conformal particle motion exceeded one grid cell in a time step.")

    def interior(self, z, y):
        g = self.g
        return conformal_step.interior(np.ascontiguousarray(z),np.ascontiguousarray(y),g.z_min,g.y_min,g.dz,g.dy,
                                       self.particle_cells)

    def regular_tracks(self, zo, yo, z, y):
        g = self.g
        if not any(self.wall_trajectory.periodic):
            return conformal_step.regular(*(np.ascontiguousarray(v) for v in (zo,yo,z,y)),g.z_min,g.y_min,g.dz,g.dy,
                                          self.particle_cells)
        # a track across a periodic seam is regular when the cells on both sides are
        wrap = lambda v,k,lo,hi: np.where(v<lo,v+(hi-lo),np.where(v>=hi,v-(hi-lo),v)) \
            if self.wall_trajectory.periodic[k] else v                                      # noqa: E731
        inside = lambda a,b: self.interior(wrap(a,0,g.z_min,g.z_max),wrap(b,1,g.y_min,g.y_max))      # noqa: E731
        dia = ((np.floor((zo-g.z_min)/g.dz)!=np.floor((z-g.z_min)/g.dz))&
               (np.floor((yo-g.y_min)/g.dy)!=np.floor((y-g.y_min)/g.dy)))
        return inside(zo,yo)&inside(z,y)&(~dia | (inside(zo,y)&inside(z,yo)))

    def _grid_edge(self,a,b):
        g = self.g
        center = (a+b)/2
        i = int(np.clip(np.floor((center[0]-g.z_min)/g.dz),0,g.nz-1))
        j = int(np.clip(np.floor((center[1]-g.y_min)/g.dy),0,g.ny-1))
        face = self.wall_trajectory.grid_face(a,b,i,j)
        if face is not None:
            k,i,j = face
            if (self.edge0,self.edge1)[k][i,j] and not self.wall_trajectory.metal_part(face,a,b):
                return k,i,j,float(np.sign(b[k]-a[k]))
        return None

    def edge_voltage(self,a,b,i,j):
        edge = self._grid_edge(a,b)
        if edge is not None:
            k,u,v,sign = edge
            return sign*np.linalg.norm(b-a)*self.fields_on_edges()[k][u,v]
        for (p,q),owner in zip(self.wall_trajectory.walls.get((i,j),()),
                               self.wall_trajectory.wall_owner.get((i,j),())):
            segment = q-p
            if abs(cross(segment,(a+b)/2-p)) < 1e-16:
                return (np.dot(b-a,segment)/np.linalg.norm(segment)*self.wall_ratio[owner]*
                        self.wall_e[self.cell_id_grid[i,j]])
        return 0.

    def gather_e(self,z,y):
        p = np.array([z,y])
        result = self.wall_trajectory.gather(p,self.edge_voltage)
        if result is not None:
            return result
        i,j = self.wall_trajectory.index(p)
        points,_ = self.wall_trajectory.cell(i,j)
        u,v = (p-points[0])/(points[2]-points[0])
        ez = ((1-v)*self.edge_voltage(points[0],points[1],i,j) +
              v*self.edge_voltage(points[3],points[2],i,j))/self.g.dz
        ey = ((1-u)*self.edge_voltage(points[0],points[3],i,j) +
              u*self.edge_voltage(points[1],points[2],i,j))/self.g.dy
        return np.array([ez,ey])

    def set_J(self,Fz,Fy,Q2,G,dt):
        if self.single_pass:
            return conformal_step.set_J(self,Fz,Fy,Q2,G,dt)
        Yee2D.set_J(self,Fz,Fy,Q2,G,dt)
        # Esirkepov sums shape differences to zero beyond the trajectory.
        # Remove cancellation roundoff without accepting physical closed-edge flux.
        for current,edge in ((self.J0,self.edge0),(self.J1,self.edge1)):
            closed = np.max(np.abs(current[~edge]),initial=0.)
            scale = max(np.max(np.abs(self.J0)),np.max(np.abs(self.J1)),1.)
            if closed > 1e-12*scale:
                i,j = np.unravel_index(np.argmax(np.abs(current)*(~edge)),current.shape)
                raise ValueError(f"Current {closed:.6g} on closed edge ({i}, {j}); scale {scale:.6g}.")
            current[~edge] = 0.
        self.particle_current = True

    def half_B(self,dt):
        if self.single_pass:
            return conformal_step.half_B(self,dt)
        if dt>self.dt_limit*(1+1e-12):
            raise ValueError("Open conformal step exceeds the cut-cell CFL bound.")
        if self._cell_b is None:
            self._cell_b = self.hand*np.bincount(
                self.cell_ids,weights=self._initial_area*self.B2[self.active])/self.area
        if self._conformal_dt != dt:
            self._conformal_dt = dt
            self._cut_ea,self._cut_eb = _Absorber.coeffs(self._e_rate,dt)
            self._cut_ba,self._cut_bb = _Absorber.coeffs(self._b_rate,dt/2)
        Yee2D.half_B(self,dt)
        field = self._cell_b
        e = np.r_[self.E0[self.b_edge0],self.E1[self.b_edge1]]
        circulation = self.curl@e
        if len(self.x_i):
            e = self.x_length*self._box_field()
            a,b = self.x_ca>0,self.x_cb>0
            np.add.at(circulation,self.x_a[a],e[a])
            np.add.at(circulation,self.x_b[b],-e[b])
        new = self._cut_ba*field + self._cut_bb*circulation/self.area
        if self.wall_cells.size:
            decay,r = _coefficients(dt/2)
            cells = self.wall_cells
            old = field[cells]
            low = self.wall_state
            old_drop = np.sum(self.wall_weights*(old-low),axis=0)
            memory = decay*low +(r-decay)*old
            factor = self._cut_bb[cells]*self.wall_rate/2
            new[cells] = (new[cells]-factor*(old_drop-np.sum(self.wall_weights*memory,axis=0)))/(
                                 1+factor*np.sum(self.wall_weights*r,axis=0))
            low[:] = memory+(1-r)*new[cells]
            self.wall_e[cells] = -np.sum(self.wall_weights*(new[cells]-low),axis=0)*self.wall_rate*(
                                   self.area[cells]/self.perimeter[cells])
        self._cell_b = new
        self.B2[self.active] = self.hand*new[self.cell_ids]
        self.B2[~self.active] = 0.

    def full_E(self,dt,axis_factor=3.0):
        if self.single_pass:
            return conformal_step.full_E(self,dt,axis_factor)
        e = np.r_[self.E0[self.b_edge0],self.E1[self.b_edge1]]
        box = self._box_field() if len(self.x_i) else None
        Yee2D.full_E(self,dt,axis_factor)
        if self.te_impedance is not None:
            self.te_impedance.apply_te(self,dt)
        h = self._cell_b if self.cell_mu is None else self._cell_b/self.cell_mu
        if self.up is None:
            rate = c*c*(h[self.b]-h[self.a])/self.distance
        else:
            rate = c*c*(self.up*h[self.b]-self.down*h[self.a])/self.distance
        if self.particle_current:
            rate -= np.r_[self.J0[self.b_edge0],self.J1[self.b_edge1]]/eps0
        if self.edge_eps is not None:
            rate /= self.edge_eps
        ea,eb = self._cut_ea,self._cut_eb
        if self.edge_sigma is not None:         # backward Euler for the ohmic term, as in Yee2D
            factor = 1/(1+eb*self.edge_sigma)
            ea,eb = ea*factor,eb*factor
        e = ea*e+eb*rate
        self.E0.fill(0.)
        self.E1.fill(0.)
        self.E0[self.b_edge0] = e[:self.n_e0]
        self.E1[self.b_edge1] = e[self.n_e0:]
        if box is None:
            self._equalize()
            return
        m = self.x_comp==0
        pick = lambda v0,v1: self._pick(m,v0,v1)        # noqa: E731
        ca = np.where(self.x_axis,axis_factor,self.x_ca)
        rate = c*c*(self.x_cb*h[self.x_b]-ca*h[self.x_a])/self.x_distance-pick(self.J0,self.J1)/eps0
        ea,eb = _Absorber.coeffs(pick(self.sE0,self.sE1),dt)
        if self.x_sigma is not None:
            factor = 1/(1+eb*self.x_sigma)
            ea,eb = ea*factor,eb*factor
        box = ea*box+eb*rate/pick(self.eps0_edge,self.eps1_edge)
        self.E0[self.x0],self.E1[self.x1] = box[m],box[~m]
        self._equalize()
        if self.seam0:
            self.E0[:,-1] = self.E0[:,0]
        if self.seam1:
            self.E1[-1,:] = self.E1[0,:]

    def _pick(self, m, v0, v1):
        out = np.empty(len(m))
        out[m],out[~m] = v0[self.x0],v1[self.x1]
        return out

    def tm_energy(self):
        e = np.r_[self.E0[self.b_edge0],self.E1[self.b_edge1]]
        weight = self.electric_area
        if self._cell_b is None:
            b2 = self.B2[self.active]**2
            area,cell = self._initial_area,self.cell_ids
        else:
            b2,area,cell = self._cell_b**2,self.area,slice(None)
        if self.edge_eps is not None:
            weight = weight*self.edge_eps
        if self.cell_mu is not None:
            area = area/self.cell_mu[cell]
        if self.up is not None:
            weight,area = weight*self.edge_radius,area*self.volume_radius[cell]
        # not np.dot: the threads of the BLAS library would compete with those of the kernels
        total = .5*eps0*FK.weighted_sum(weight,e**2)+.5/mu0*FK.weighted_sum(area,b2)
        if len(self.x_i):
            m = self.x_comp==0
            around = 2*np.pi if self.g.rz else 1.
            face = np.empty(len(m))
            face[m],face[~m] = np.asarray(self.Az)[self.x0[1]],self.Ay[self.x1]
            total += .5*eps0*around*np.dot(self.x_length*face*self._pick(m,self.eps0_edge,self.eps1_edge),
                                           self._box_field()**2)
        return float(total)

    def energy(self):
        g = self.g
        around = 2*np.pi if g.rz else 1.
        bz,by = (self.inv_mu[0],self.inv_mu[1]) if self.macro else (1.,1.)
        wz = g.wz[:,None]
        ring = self.rh if g.rz else 1.
        te = .5*eps0*(np.sum(self.er2*self.E2**2*g.node_volume)+c*c*(
            around*np.sum(bz*self.B0**2*wz*ring)*g.dy+np.sum(by*self.B1**2*g.wr[None,:])*g.dz))
        return self.tm_energy()+float(te)
