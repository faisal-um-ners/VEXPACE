"""Experimental trajectory flux and wall-charge ledger for convex cut cells.

Fluxes are integrated charges, not current densities. This kernel does not
apply the fluxes to Maxwell's equations. A cut-edge field gather and the
surface-charge coupling must be supplied before use in a PIC step.
"""
from collections import defaultdict
from functools import lru_cache

import numpy as np


def _clip(points, axis, bound, sign):
    result = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        da, db = sign*(bound-a[axis]), sign*(bound-b[axis])
        if da >= 0:
            result.append(a)
        if (da >= 0) != (db >= 0):
            point = a + (b-a)*da/(da-db)
            point[axis] = bound
            result.append(point)
    return np.asarray(result)


def _node(point):
    # Round roundoff from clipping a shared grid edge in its two adjacent cells.
    return tuple(np.rint(point/1e-13).astype(np.int64))


class WallTrajectory:
    """Charge-conserving particle trajectories and surface transfers on a polygon."""
    def __init__(self, z, y, outline):
        self.z, self.y = np.asarray(z), np.asarray(y)
        self.outline = np.asarray(outline, dtype=float)
        following = np.roll(self.outline, -1, axis=0)
        edges = following-self.outline
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths<=0):
            raise ValueError("Boundary polygon has repeated consecutive vertices")
        self.normals = np.column_stack((edges[:,1],-edges[:,0]))/lengths[:,None]
        self.limits = np.sum(self.normals*self.outline,axis=1)
        if (self.outline @ self.normals.T - self.limits).max()>1e-12:
            raise ValueError("Boundary polygon must be convex and counterclockwise")

    @lru_cache(maxsize=4096)
    def cell(self, i, j):
        bounds = self.z[i],self.z[i+1],self.y[j],self.y[j+1]
        zl,zh,yl,yh = bounds
        regular = np.array([[zl,yl],[zh,yl],[zh,yh],[zl,yh]])
        if (regular @ self.normals.T - self.limits).max() <= 0:
            return regular,True
        points = self.outline
        for axis,bound,sign in ((0,zl,-1),(0,zh,1),(1,yl,-1),(1,yh,1)):
            points = _clip(points,axis,bound,sign)
            if not points.size:
                break
        # Remove near-duplicate vertices created where the wall touches a grid vertex.
        keys = [_node(v) for v in points]
        keep = [k for k in range(len(points)) if keys[k]!=keys[k-1]]
        return points[keep],False

    def index(self, point):
        return (np.searchsorted(self.z,point[0],side="right")-1,
                np.searchsorted(self.y,point[1],side="right")-1)

    def hit_fraction(self, start, end):
        start, end = np.asarray(start), np.asarray(end)
        margin = self.limits-self.normals@start
        if margin.min() < -1e-12:
            raise ValueError("Particle starts outside the conformal cavity")
        approach = self.normals@(end-start)
        crossing = approach>1e-15
        if not crossing.any():
            return None
        fraction = float(np.min(margin[crossing]/approach[crossing]))
        return np.clip(fraction,0.,1.) if fraction<=1. else None

    @staticmethod
    def edge_flux(flux, a, b, value):
        na,nb = _node(a),_node(b)
        if na!=nb:
            if na<nb:
                flux[na,nb] += value
            else:
                flux[nb,na] -= value

    def rectangle_flux(self, flux, points, start, end, q):
        # Integrated bilinear nodal shape on a straight path segment.
        origin, extent = points[0],points[2]-points[0]
        u,v = (start-origin)/extent,(end-origin)/extent
        a,b = (u+v)/2
        dz,dy = q*(v-u)
        for i,j,flow in ((0,1,dz*(1-b)),(3,2,dz*b),(0,3,dy*(1-a)),(1,2,dy*a)):
            self.edge_flux(flux,points[i],points[j],flow)
        return np.array([(1-u[0])*(1-u[1]),u[0]*(1-u[1]),u[0]*u[1],(1-u[0])*u[1]]), np.array([
            (1-v[0])*(1-v[1]),v[0]*(1-v[1]),v[0]*v[1],(1-v[0])*v[1]])

    @staticmethod
    def weights(triangle, point):
        pair = np.linalg.solve((triangle[1:]-triangle[0]).T,point-triangle[0])
        return np.r_[1-pair.sum(),pair]

    def triangles(self, points):
        return [(0, k, k+1) for k in range(1, len(points)-1)]

    def wall_tangent(self, point):
        k = np.argmax(self.normals@point-self.limits)
        return np.array([-self.normals[k,1], self.normals[k,0]])

    def cut_flux(self, flux, points, start, end, q):
        # Fan triangulation. Whitney integral on each straight subsegment is
        # q*(lambda_i(start)*lambda_j(end)-lambda_j(start)*lambda_i(end)).
        # A diagonal is represented on the cell perimeter by a fixed directed
        # path with the same incidence, so it introduces no extra charge node.
        initial, final = np.zeros(len(points)),np.zeros(len(points))
        covered = 0.
        for ids in self.triangles(points):
            triangle = points[list(ids)]
            edges = triangle[1:]-triangle[0]
            if abs(edges[0,0]*edges[1,1]-edges[1,0]*edges[0,1])<1e-26:
                continue
            a,b = self.weights(triangle,start),self.weights(triangle,end)
            change = b-a
            pos,neg = change>1e-14,change< -1e-14
            if np.any(a[~(pos|neg)]< -1e-9):
                continue
            lo = max(0.,np.max(-a[pos]/change[pos],initial=-np.inf))
            hi = min(1.,np.min(-a[neg]/change[neg],initial=np.inf))
            if hi-lo<1e-10:
                continue
            left,right = a+lo*change,a+hi*change
            covered += hi-lo
            if lo<1e-8:
                initial[list(ids)] = left
            if hi>1-1e-8:
                final[list(ids)] = right
            for p,r in ((0,1),(1,2),(0,2)):
                charge = q*(left[p]*right[r]-left[r]*right[p])
                i,j = ids[p],ids[r]
                if i>j:
                    i,j,charge = j,i,-charge
                if i==0 and j==len(points)-1:
                    self.edge_flux(flux,points[0],points[-1],charge)
                else:
                    for edge in range(i,j):
                        self.edge_flux(flux,points[edge],points[edge+1],charge)
        if abs(covered-1)>1e-7 or not np.isclose(initial.sum(),1) or not np.isclose(final.sum(),1):
            raise ValueError("Cut-cell trajectory could not be represented on its triangle fan")
        return initial, final

    def gather(self, point, voltage):
        """Adjoint electric gather of the routed Whitney flux in a cut cell."""
        i,j = self.index(point)
        points,regular = self.cell(i,j)
        if regular:
            return None
        for ids in self.triangles(points):
            triangle = points[list(ids)]
            chart = (triangle[1:]-triangle[0]).T
            if abs(np.linalg.det(chart))<1e-26:
                continue
            weights = self.weights(triangle,point)
            if weights.min()< -1e-9:
                continue
            grad = np.linalg.inv(chart)
            grad = np.vstack((-grad.sum(axis=0),grad))
            field = np.zeros(2)
            for p,r in ((0,1),(1,2),(0,2)):
                a,b = ids[p],ids[r]
                sign = 1 if a<b else -1
                a,b = min(a,b),max(a,b)
                if a==0 and b==len(points)-1:
                    V = voltage(points[0],points[-1],i,j)
                else:
                    V = sum(voltage(points[k],points[k+1],i,j) for k in range(a,b))
                field += sign*V*(weights[p]*grad[r]-weights[r]*grad[p])
            return field
        raise ValueError("Particle has no valid cut-cell field stencil")

    def deposit(self, start, end, q):
        """Return edge flux, initial/end nodal charge and the collection point.

        If the trajectory hits the wall, end nodal charge belongs to the wall
        ledger. Otherwise it remains attached to the moving particle.
        """
        start,end = np.asarray(start),np.asarray(end)
        hit = self.hit_fraction(start,end)
        if hit is not None:
            end = start+hit*(end-start)
        displacement = end-start
        switches = [np.array([0.,1.])]
        for axis, grid in enumerate((self.z,self.y)):
            if displacement[axis]!=0:
                t = (grid-start[axis])/displacement[axis]
                switches.append(t[(t>1e-12)&(t<1.-1e-12)])
        cuts = np.sort(np.concatenate(switches))
        cuts = cuts[np.r_[True,np.diff(cuts)>1e-12]]
        flux = defaultdict(float)
        for k,(s,t) in enumerate(zip(cuts[:-1],cuts[1:])):
            a,b = start+s*displacement,start+t*displacement
            points,regular = self.cell(*self.index((a+b)/2))
            if len(points)<3:
                raise ValueError("Trajectory entered a cell with no vacuum polygon")
            method = self.rectangle_flux if regular else self.cut_flux
            left,right = method(flux,points,a,b,q)
            if k==0:
                began = {_node(p):q*w for p,w in zip(points,left)}
            ended = {_node(p):q*w for p,w in zip(points,right)}
        return dict(flux=dict(flux),start_charge=began,end_charge=ended,
                    collected=hit is not None,end=end)
