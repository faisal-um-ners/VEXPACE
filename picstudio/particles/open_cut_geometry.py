"""Vacuum apertures and first copper intersections for open planar cut cells."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .conformal_wall import WallTrajectory
from .grating_wall import GratingWall, cross


class OpenCutGeometry(WallTrajectory):
    """A copper union inside a rectangular domain, with one vacuum fragment per cell."""

    triangles = GratingWall.triangles

    def __init__(self, grid, shapes):
        try:
            import shapely
        except ImportError as exc:
            raise RuntimeError("Open conformal PIC requires Shapely 2.1 or later.") from exc
        self.z, self.y = grid.z, grid.y
        self.grid = grid
        self.shapes = shapes
        size = grid.dz*grid.dy
        self.tol = min(grid.dz,grid.dy)*1e-4
        # Polygon models carry about 0.1 nm of padding so that the painted cells include
        # their edges. Snap vertices within 1e-4 of a cell (1 nm on a 10 um mesh) to the
        # Yee face, or flat walls on a grid line would cut every cell beside them.
        metals = []
        for shape in shapes:
            points = shape.outline()[0].copy()
            for k,(start,step) in enumerate(((grid.z_min,grid.dz),(grid.y_min,grid.dy))):
                faces = start + np.rint((points[:,k]-start)/step)*step
                points[:,k] = np.where(abs(points[:,k]-faces)<=self.tol,faces,points[:,k])
            metal = shapely.Polygon(points)
            if not metal.is_valid:
                raise ValueError("Metal polygon is invalid after grid-tolerance snapping.")
            metals.append(metal)
        self.metal = shapely.union_all(metals)
        shapely.prepare(self.metal)
        self.shapely = shapely
        self.cut = {}
        self.area = np.full((grid.nz,grid.ny),size)
        # The bounding rectangle limits expensive polygon operations to the wall region.
        zlo,ylo,zhi,yhi = self.metal.bounds
        iz = np.flatnonzero((self.z[:-1]<zhi)&(self.z[1:]>zlo))
        iy = np.flatnonzero((self.y[:-1]<yhi)&(self.y[1:]>ylo))
        i,j = (v.ravel() for v in np.meshgrid(iz,iy,indexing="ij"))
        boxes = shapely.box(self.z[i],self.y[j],self.z[i+1],self.y[j+1])
        solid = shapely.covers(self.metal,boxes)
        mixed = ~solid & shapely.intersects(self.metal,boxes)
        self.area[i[solid],j[solid]] = 0.
        keep = shapely.difference(boxes[mixed],self.metal)
        for a,b,vac in zip(i[mixed],j[mixed],keep):
            if vac.area >= (1-1e-11)*size:
                continue
            if vac.area<=1e-11*size:
                self.area[a,b] = 0.
                continue
            if vac.geom_type != "Polygon" or len(vac.interiors):
                raise ValueError(f"Disconnected or perforated open cut cell at ({a}, {b}).")
            points = np.asarray(shapely.orient_polygons(vac).exterior.coords)[:-1].copy()
            self.area[a,b] = vac.area
            self.cut[a,b] = points
        self.open_z = np.zeros((grid.nz,grid.ny+1))
        self.open_y = np.zeros((grid.nz+1,grid.ny))
        active = self.area > 0
        self.open_z[:,1:-1] = grid.dz*(active[:,:-1]&active[:,1:])
        self.open_y[1:-1,:] = grid.dy*(active[:-1,:]&active[1:,:])
        # A grid edge can be open over part of its length only, e.g. where a tooth top on a
        # grid line ends inside a cell. The cells on both sides then get a node at the end of
        # the opening, and the rest of that edge is metal.
        self.metal_faces = defaultdict(list)
        adjacent = set(self.cut)
        faces = {(c,i,j+k) if c==0 else (c,i+k,j) for i,j in self.cut for c in (0,1) for k in (0,1)}
        for c,m,n in sorted(faces):
            if (n in (0,grid.ny)) if c==0 else (m in (0,grid.nz)):
                continue
            cells = ((m,n-1),(m,n)) if c==0 else ((m-1,n),(m,n))
            spans = [self._face_span(cell,c,m,n) for cell in cells]
            opening = (0.,0.)
            if None not in spans:
                opening = max(s[0] for s in spans),min(s[1] for s in spans)
            length = opening[1]-opening[0]
            if length<=1e-12:
                length = 0.
            (self.open_z,self.open_y)[c][m,n] = length
            if not length:
                # Metal closes this side, also for a full cell next to a cut one.
                adjacent.update(cell for cell in cells if self.area[cell]>0)
                continue
            for cell,span in zip(cells,spans):
                for lo,hi,end in ((span[0],opening[0],0),(opening[1],span[1],1)):
                    if hi-lo>1e-12:
                        self._split_edge(cell,c,m,n,opening[end])
                        self.metal_faces[c,m,n].append((lo,hi))

        self.walls = defaultdict(list)
        self.perimeter = np.zeros_like(self.area)
        boundary = active[:,1:] ^ active[:,:-1]
        adjacent.update(self.cut)
        for i,j in zip(*np.nonzero(boundary)):
            adjacent.add((i,j+int(active[i,j+1])))
        boundary = active[1:,:] ^ active[:-1,:]
        for i,j in zip(*np.nonzero(boundary)):
            adjacent.add((i+int(active[i+1,j]),j))
        for i,j in adjacent:
            points,_ = self.cell(i,j)
            for a,b in zip(points,np.roll(points,-1,axis=0)):
                d = b-a
                length = np.linalg.norm(d)
                if length<1e-13:
                    continue
                face = self.grid_face(a,b,i,j)
                if face is not None:
                    c,m,n = face
                    if (c==0 and n in (0,grid.ny)) or (c==1 and m in (0,grid.nz)):
                        continue
                    aperture = (self.open_z,self.open_y)[c][m,n]
                    if aperture>1e-12 and not self.metal_part(face,a,b):
                        if abs(aperture-length)>1e-11:
                            # A side subdivided at a collinear wall vertex needs
                            # separate electric degrees of freedom.
                            raise ValueError(f"Unsupported partial shared aperture at ({i}, {j}).")
                        continue
                self.walls[i,j].append((a,b))
                self.perimeter[i,j] += length

    def _face_span(self,cell,c,m,n):
        """Interval over which the vacuum of a cell touches grid edge (c, m, n), or None."""
        if not self.area[cell]:
            return None
        if cell not in self.cut:
            return (self.z[m],self.z[m+1]) if c==0 else (self.y[n],self.y[n+1])
        points = self.cut[cell]
        on_face = abs(points[:,1-c]-(self.y[n] if c==0 else self.z[m]))<1e-12
        ends = [sorted((points[k-1,c],points[k,c])) for k in range(len(points)) if on_face[k-1] and on_face[k]]
        ends = sorted(e for e in ends if e[1]-e[0]>1e-13)
        if not ends:
            return None
        if any(b[0]-a[1]>1e-12 for a,b in zip(ends,ends[1:])):
            raise ValueError(f"Two separate openings on one side of open cut cell {cell}.")
        return ends[0][0],ends[-1][1]

    def _split_edge(self,cell,c,m,n,where):
        """Add the end of a partial opening to the vacuum polygon of a cell."""
        if cell not in self.cut:
            i,j = cell
            l,r,b,t = self.z[i],self.z[i+1],self.y[j],self.y[j+1]
            self.cut[cell] = np.array([[l,b],[r,b],[r,t],[l,t]])
        points = self.cut[cell]
        node = np.array([where,self.y[n]] if c==0 else [self.z[m],where])
        for k in range(len(points)):
            a,b = points[k-1],points[k]
            if (max(abs(a[1-c]-node[1-c]),abs(b[1-c]-node[1-c]))<1e-12 and
                    min(a[c],b[c])+1e-13<where<max(a[c],b[c])-1e-13):
                self.cut[cell] = np.insert(points,k,node,axis=0)
                return

    def metal_part(self,face,a,b):
        """Whether the segment a-b lies on the metal part of a partly open grid edge."""
        middle = (a[face[0]]+b[face[0]])/2
        return any(lo<middle<hi for lo,hi in self.metal_faces.get(face,()))

    def grid_face(self,a,b,i,j):
        for f in (j,j+1):
            if max(abs(a[1]-self.y[f]),abs(b[1]-self.y[f]))<1e-12:
                return 0,i,f
        for f in (i,i+1):
            if max(abs(a[0]-self.z[f]),abs(b[0]-self.z[f]))<1e-12:
                return 1,f,j
        return None

    @lru_cache(maxsize=4096)
    def cell(self,i,j):
        if (i,j) in self.cut:
            return self.cut[i,j],False
        l,r,b,t = self.z[i],self.z[i+1],self.y[j],self.y[j+1]
        return np.array([[l,b],[r,b],[r,t],[l,t]]),True

    def contains(self,z,y):
        g = self.grid
        i = np.clip(np.floor((z-g.z_min)/g.dz).astype(int),0,g.nz-1)
        j = np.clip(np.floor((y-g.y_min)/g.dy).astype(int),0,g.ny-1)
        inside = ((z>=g.z_min)&(z<g.z_max)&(y>=g.y_min)&(y<g.y_max)&(self.area[i,j]>0))
        cut = inside & (self.area[i,j] < (1-1e-11)*g.dz*g.dy)
        inside[cut] &= ~self.shapely.contains_xy(self.metal,z[cut],y[cut])
        return inside

    def hit_fraction(self,start,end):
        a,b = (np.array(self.index(p)) for p in (start,end))
        lower = np.maximum(np.minimum(a,b),0)
        upper = np.minimum(np.maximum(a,b),np.array(self.area.shape)-1)
        segments = [segment for i in range(lower[0],upper[0]+1)
                    for j in range(lower[1],upper[1]+1) for segment in self.walls.get((i,j),())]
        g = self.grid
        for side,edge in enumerate(((g.z_min,g.y_max,g.z_min,g.y_min),
                                     (g.z_max,g.y_min,g.z_max,g.y_max),
                                     (g.z_min,g.y_min,g.z_max,g.y_min),
                                     (g.z_max,g.y_max,g.z_min,g.y_max)),1):
            axis = (side-1)//2
            if (side%2 and end[axis]<edge[axis]) or (side%2==0 and end[axis]>=edge[axis]):
                segments.append((np.array(edge[:2]),np.array(edge[2:])))
        if not segments:
            return None
        first,last = np.asarray(segments).transpose(1,0,2)
        d = end-start
        edges = last-first
        denom = cross(d,edges)
        away = denom>1e-24
        t = cross(first[away]-start,edges[away])/denom[away]
        u = cross(first[away]-start,d)/denom[away]
        hit = t[(t>=-1e-9)&(t<=1+1e-9)&(u>=-1e-9)&(u<=1+1e-9)]
        return float(np.clip(hit.min(),0,1)) if hit.size else None

    def collection_flag(self,point,old,new):
        displacement = np.asarray(new)-old
        probe = point+3*self.tol*displacement/max(np.linalg.norm(displacement),self.tol)
        g = self.grid
        for lo,hi,v,code in ((g.z_min,g.z_max,probe[0],1),(g.y_min,g.y_max,probe[1],3)):
            if v<lo:
                return code
            if v>=hi:
                return code+1
        for index,shape in reversed(list(enumerate(self.shapes))):
            if shape.contains(*probe):
                return index+10
        raise ValueError("Open conformal trajectory hit an unassigned conductor.")
