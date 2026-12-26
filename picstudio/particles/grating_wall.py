"""Cut geometry and particle flux for a planar piecewise-linear groove profile."""
from functools import lru_cache

import numpy as np

from .conformal_wall import WallTrajectory, _clip, _node


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


class GratingWall(WallTrajectory):
    """Vacuum above a strictly ordered lower profile, with a flat ceiling."""

    def __init__(self, z, y, outline):
        self.z, self.y = z, y
        zlo, ylo = outline.min(axis=0)
        zhi, yhi = outline.max(axis=0)
        ceiling = (outline[:,1] == yhi)
        self.floor = outline[~ceiling]
        if (len(self.floor) < 3 or ceiling.sum() != 2 or
                sorted(outline[ceiling,0]) != [zlo, zhi] or
                tuple(self.floor[[0,-1],0]) != (zlo,zhi) or
                np.any(np.diff(self.floor[:,0]) <= 0)):
            raise ValueError("Off-grid grating requires a single-valued lower profile and a flat ceiling.")
        self.outline = np.vstack((self.floor, [zhi,yhi], [zlo,yhi]))
        self.bounds = zlo,zhi,ylo,yhi
        self.edges = np.roll(self.outline,-1,axis=0)-self.outline
        if zlo <= z[0] or zhi >= z[-1] or ylo <= y[0] or yhi >= y[-1]:
            raise ValueError("Off-grid grating enclosure must be strictly inside the simulation box.")

    def contains(self, z, y):
        zlo,zhi,_,yhi = self.bounds
        return ((z>=zlo)&(z<=zhi)&(y<=yhi)&
                (y>=np.interp(z,*self.floor.T)-1e-13))

    @lru_cache(maxsize=4096)
    def cell(self, i, j):
        zl,zh,yl,yh = self.z[i],self.z[i+1],self.y[j],self.y[j+1]
        zlo,zhi,ylo,yhi = self.bounds
        left,right = max(zl,zlo),min(zh,zhi)
        if left>=right or yl>=yhi or yh<=ylo:
            return np.empty((0,2)),False
        inside = self.floor[(self.floor[:,0]>left)&(self.floor[:,0]<right)]
        zs = np.r_[left,inside[:,0],right]
        ys = np.interp(zs,*self.floor.T)
        if ys.min()>=yh:
            return np.empty((0,2)),False
        if left==zl and right==zh and ys.max()<=yl and yh<=yhi:
            return np.array([[zl,yl],[zh,yl],[zh,yh],[zl,yh]]),True
        # Disconnected cell fragments need independent magnetic degrees of freedom.
        crosses = (ys[:-1]<yh)&(ys[1:]>=yh)
        if (int(crosses.sum())+int(ys[-1]<yh))>1:
            raise ValueError("Off-grid wall splits a grid cell into disconnected vacuum pieces.")
        points = np.vstack((np.column_stack((zs,ys)), [right,yhi], [left,yhi]))
        for bound,sign in ((yl,-1),(yh,1)):
            points = _clip(points,1,bound,sign)
        keys = [_node(p) for p in points]
        return points[[k for k in range(len(keys)) if keys[k]!=keys[k-1]]],False

    def hit_fraction(self, start, end):
        if not self.contains(*start):
            raise ValueError("Particle starts outside the off-grid grating vacuum.")
        d = end-start
        a = self.outline-start
        denom = cross(d,self.edges)
        # Only outward crossings of the counterclockwise wall count.
        outward = denom>1e-24
        t = cross(a[outward],self.edges[outward])/denom[outward]
        u = cross(a[outward],d)/denom[outward]
        hit = t[(t>=-1e-9)&(t<=1+1e-9)&(u>=-1e-9)&(u<=1+1e-9)]
        return float(np.clip(hit.min(),0,1)) if hit.size else None

    def wall_tangent(self, point):
        v = point-self.outline
        length = np.linalg.norm(self.edges,axis=1)
        t = np.clip(np.sum(v*self.edges,axis=1)/length**2,0,1)
        closest = np.argmin(np.linalg.norm(v-t[:,None]*self.edges,axis=1))
        return self.edges[closest]/length[closest]

    def triangles(self, points):
        # Ear clipping retains the original perimeter nodes in concave cells.
        ids = list(range(len(points)))
        result = []
        while len(ids)>3:
            for n,j in enumerate(ids):
                i,k = ids[n-1],ids[(n+1)%len(ids)]
                a,b,c = points[[i,j,k]]
                if cross(b-a,c-a)<=1e-26:
                    continue
                inner = points[[q for q in ids if q not in (i,j,k)]]
                if np.any((cross(b-a,inner-a)>=-1e-26)&(cross(c-b,inner-b)>=-1e-26)&
                          (cross(a-c,inner-c)>=-1e-26)):
                    continue
                result.append((i,j,k))
                ids.pop(n)
                break
            else:
                raise ValueError("Could not triangulate grating cut cell.")
        return result+[tuple(ids)]
