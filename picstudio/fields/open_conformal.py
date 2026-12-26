"""Open conformal TM update coupled to the native TE Yee channel."""
import numpy as np

from ..constants import c, eps0
from ..particles.open_cut_geometry import OpenCutGeometry
from ..particles.grating_wall import cross
from .conformal_cavity import ConformalCavity2D
from .fdtd import Yee2D, _Absorber
from .surface_impedance import SurfaceImpedance2D, _coefficients


class OpenConformal2D(ConformalCavity2D):
    """TM uses exact copper apertures; TE retains the existing Yee/SIBC update."""

    open_conformal = True

    def __init__(self, grid, mats, boundaries, conductivity):
        trajectory = OpenCutGeometry(grid,mats.shapes)
        super().__init__(grid,mats,boundaries,conductivity,True,trajectory)
        for side,area in (("z_min",trajectory.area[0,:]),("z_max",trajectory.area[-1,:]),
                          ("y_min",trajectory.area[:,0]),("y_max",trajectory.area[:,-1])):
            if boundaries[side]["field"]=="surface_impedance" and np.any(area):
                raise ValueError("Open conformal surface-impedance box faces must be behind the metal.")
        self.te_impedance = SurfaceImpedance2D(mats,boundaries)
        self.dt_limit = min(self.dt_limit,1/(c*np.hypot(1/grid.dz,1/grid.dy)))
        self._b_rate = np.bincount(
            self.cell_ids,weights=self._initial_area*self.sB2[self.active])/self.area
        self._e_rate = np.r_[self.sE0[self.edge0],self.sE1[self.edge1]]
        full = np.isclose(trajectory.area,grid.dz*grid.dy,rtol=0,atol=1e-10*grid.dz*grid.dy)
        self.particle_cells = (full & self.edge0[:,:-1] & self.edge0[:,1:] &
                               self.edge1[:-1,:] & self.edge1[1:,:])
        for cell in trajectory.cut:         # also full cells beside a partly metal grid edge
            self.particle_cells[cell] = False
        self.particle_current = False
        self._conformal_dt = None

    def check_particles(self, sp, old=None):
        if old is not None and (np.any(abs(sp.z-old[0])>=self.g.dz) or
                                np.any(abs(sp.y-old[1])>=self.g.dy)):
            raise ValueError("Open conformal particle motion exceeded one grid cell in a time step.")

    def regular_tracks(self, zo, yo, z, y):
        g = self.g
        dia = ((np.floor((zo-g.z_min)/g.dz)!=np.floor((z-g.z_min)/g.dz))&
               (np.floor((yo-g.y_min)/g.dy)!=np.floor((y-g.y_min)/g.dy)))
        return self.interior(zo,yo)&self.interior(z,y)&(~dia | (self.interior(zo,y)&self.interior(z,yo)))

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
            return sign*np.linalg.norm(b-a)*(self.E0,self.E1)[k][u,v]
        for p,q in self.wall_trajectory.walls.get((i,j),()):
            segment = q-p
            if abs(cross(segment,(a+b)/2-p)) < 1e-16:
                return np.dot(b-a,segment)/np.linalg.norm(segment)*self.wall_e[self.cell_id_grid[i,j]]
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
        if dt>self.dt_limit*(1+1e-12):
            raise ValueError("Open conformal step exceeds the cut-cell CFL bound.")
        if self._cell_b is None:
            self._cell_b = np.bincount(
                self.cell_ids,weights=self._initial_area*self.B2[self.active])/self.area
        if self._conformal_dt != dt:
            self._conformal_dt = dt
            self._cut_ea,self._cut_eb = _Absorber.coeffs(self._e_rate,dt)
            self._cut_ba,self._cut_bb = _Absorber.coeffs(self._b_rate,dt/2)
        Yee2D.half_B(self,dt)
        field = self._cell_b
        e = np.r_[self.E0[self.edge0],self.E1[self.edge1]]
        new = self._cut_ba*field + self._cut_bb*(self.curl@e)/self.area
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
        self.B2[self.active] = new[self.cell_ids]
        self.B2[~self.active] = 0.

    def full_E(self,dt,axis_factor=3.0):
        e = np.r_[self.E0[self.edge0],self.E1[self.edge1]]
        Yee2D.full_E(self,dt,axis_factor)
        self.te_impedance.apply_te(self,dt)
        b = self._cell_b
        rate = c*c*(b[self.b]-b[self.a])/self.distance
        if self.particle_current:
            rate -= np.r_[self.J0[self.edge0],self.J1[self.edge1]]/eps0
        e = self._cut_ea*e+self._cut_eb*rate
        self.E0.fill(0.)
        self.E1.fill(0.)
        self.E0[self.edge0] = e[:self.n_e0]
        self.E1[self.edge1] = e[self.n_e0:]

    def tm_energy(self):
        return super().energy()

    def energy(self):
        g = self.g
        te = .5*(eps0*np.sum(self.E2**2*self.vol)+
                 eps0*c*c*(np.sum(self.B0**2*g.wz[:,None])*g.dy+
                           np.sum(self.B1**2*g.wr[None,:])*g.dz))
        return self.tm_energy()+float(te)
