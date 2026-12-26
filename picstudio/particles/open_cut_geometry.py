"""Vacuum apertures and first copper intersections for open planar cut cells."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .conformal_wall import WallTrajectory
from .grating_wall import GratingWall, cross


def _traced(shape, grid):
    """Polygons of a shape given by an expression, traced on a mesh of a quarter cell.  Every vertex is
    moved onto the true boundary by bisection; sharp corners are cut off within that quarter cell."""
    from contourpy import FillType, contour_generator
    z = np.linspace(grid.z_min-grid.dz,grid.z_max+grid.dz,4*(grid.nz+2)+1)
    low = 0. if grid.on_axis else grid.y_min-grid.dy
    y = np.arange(4*(grid.ny+2-int(grid.on_axis))+1)*grid.dy/4+low
    Z,Y = np.meshgrid(z,y)
    inside = np.broadcast_to(shape.contains(Z,Y),Z.shape).astype(float)
    # close the outline just outside the sampled box
    pz,py = (np.r_[v[0]-(v[1]-v[0]),v,2*v[-1]-v[-2]] for v in (z,y))
    padded = np.pad(inside,1)
    filled = contour_generator(pz,py,padded,fill_type=FillType.OuterOffset).filled(.5,2.)
    result = []
    for points,offsets in zip(*filled):
        points = points.copy()
        iz,iy = ((points[:,k]-v[0])/(v[1]-v[0]) for k,v in ((0,pz),(1,py)))
        along_z = abs(iz-np.rint(iz))>.25               # the vertex sits halfway along a z-edge
        a,b = points.copy(),points.copy()
        a[along_z,0],b[along_z,0] = pz[np.floor(iz[along_z]).astype(int)],pz[np.ceil(iz[along_z]).astype(int)]
        a[~along_z,1],b[~along_z,1] = py[np.floor(iy[~along_z]).astype(int)],py[np.ceil(iy[~along_z]).astype(int)]
        box = (pz[1]-1e-12,pz[-2]+1e-12,py[1]-1e-12,py[-2]+1e-12)

        def solid(p):
            ok = (p[:,0]>=box[0])&(p[:,0]<=box[1])&(p[:,1]>=box[2])&(p[:,1]<=box[3])
            return ok&np.broadcast_to(shape.contains(p[:,0],p[:,1]),ok.shape)
        first = solid(a)
        for _ in range(40):
            middle = (a+b)/2
            same = solid(middle)==first
            a[same],b[~same] = middle[same],middle[~same]
        points = (a+b)/2
        rings = []
        for lo,hi in zip(offsets[:-1],offsets[1:]):
            ring = points[lo:hi]
            keep = np.r_[True,np.linalg.norm(np.diff(ring,axis=0),axis=1)>1e-9*min(grid.dz,grid.dy)]
            ring = ring[keep]
            if len(ring)>=4:
                rings.append(ring)
        if rings:
            result.append(rings)
    return result


def outlines(shape, sagitta):
    """Closed outline rings of a shape; curves become polygons that deviate by at most ``sagitta``."""
    if shape.kind in ("rectangle","polygon"):
        return [shape.outline()[0]]
    if shape.kind == "ellipse":
        z,y,a,b = shape.p
        rings = [(a,b)]
    elif shape.kind == "annulus":
        z,y,inner,outer = shape.p
        rings = [(outer,outer)]+([(inner,inner)] if inner>0 else [])
    else:
        z,y,radius = shape.p
        rings = [(radius,radius)]
    result = []
    for a,b in rings:
        # A chord of a circle of radius r with n sides deviates by r (pi/n)^2 / 2; half of it inwards
        # and half outwards keeps the enclosed area.
        n = 4*int(np.ceil(max(16,np.pi*np.sqrt(max(a,b)/(2*sagitta)))/4))
        t = 2*np.pi*(np.arange(n+1)%n)/n
        scale = np.sqrt(2*np.pi/n/np.sin(2*np.pi/n))
        result.append(np.column_stack((z+scale*a*np.cos(t),y+scale*b*np.sin(t))))
    return result


class OpenCutGeometry(WallTrajectory):
    """A copper union inside a rectangular domain, with one vacuum fragment per cell."""

    triangles = GratingWall.triangles

    def __init__(self, grid, shapes, materials=None, periodic=(False,False), open_sides=()):
        """``periodic``: per axis; ``open_sides``: box sides that are symmetry planes (or the axis)."""
        try:
            import shapely
        except ImportError as exc:
            raise RuntimeError("Open conformal PIC requires Shapely 2.1 or later.") from exc
        self.z, self.y = grid.z, grid.y
        self.grid = grid
        self.shapes = shapes
        self.shapely = shapely
        self.periodic,self.open_sides = periodic,tuple(open_sides)
        self.materials = list(materials) if materials is not None else ["surface_impedance"]*len(shapes)
        size = grid.dz*grid.dy
        self.tol = min(grid.dz,grid.dy)*1e-4
        self._paint()
        shapely.prepare(self.metal)
        self.cut = {}
        self.area = np.full((grid.nz,grid.ny),size)
        # The bounding rectangle limits expensive polygon operations to the wall region.
        zlo,ylo,zhi,yhi = self.metal.bounds if not self.metal.is_empty else (0.,0.,0.,0.)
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
            if vac.geom_type != "Polygon":      # round-off specks
                parts = [q for q in shapely.get_parts(vac) if q.area>1e-11*size]
                vac = parts[0] if len(parts)==1 else vac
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
        self.openings = {}                      # open interval of the grid edges beside cut cells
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
            self.openings[c,m,n] = opening
            if not length:
                # Metal closes this side, also for a full cell next to a cut one.
                adjacent.update(cell for cell in cells if self.area[cell]>0)
                continue
            for cell,span in zip(cells,spans):
                for lo,hi,end in ((span[0],opening[0],0),(opening[1],span[1],1)):
                    if hi-lo>1e-12:
                        self._split_edge(cell,c,m,n,opening[end])
                        self.metal_faces[c,m,n].append((lo,hi))

        self._box_edges(active,adjacent)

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
                    if ((c==0 and n in (0,grid.ny)) or (c==1 and m in (0,grid.nz))) and not self.periodic[1-c]:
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

        self._surfaces()

    def _box_edges(self,active,adjacent):
        """Openings of the grid edges on the box sides that carry a field: symmetry planes, the axis,
        and the seams of periodic sides, where the cells of both ends have to be open."""
        g = self.grid
        last = {0:g.ny,1:g.nz}
        for c,(low,high) in ((1,("z_min","z_max")),(0,("y_min","y_max"))):
            opened = (self.open_z,self.open_y)[c]
            count = (g.nz,g.ny)[c]
            for k in range(count):
                index = (lambda f: (c,k,f)) if c==0 else (lambda f: (c,f,k))
                ends = [((k,0) if c==0 else (0,k),index(0),low),
                        ((k,g.ny-1) if c==0 else (g.nz-1,k),index(last[c]),high)]
                if not self.periodic[1-c]:
                    for cell,face,side in ends:
                        if side in self.open_sides and self.area[cell]>0:
                            span = self._face_span(cell,*face) or (0.,0.)
                            self.openings[face] = span
                            opened[face[1:]] = span[1]-span[0]
                    continue
                spans = [self._face_span(cell,*face) for cell,face,_ in ends]
                opening = (0.,0.)
                if None not in spans:
                    opening = max(s[0] for s in spans),min(s[1] for s in spans)
                length = opening[1]-opening[0] if opening[1]-opening[0]>1e-12 else 0.
                for (cell,face,_),span in zip(ends,spans):
                    self.openings[face] = opening
                    opened[face[1:]] = length
                    if not length:
                        if self.area[cell]>0:
                            adjacent.add(cell)
                        continue
                    for lo,hi,end in ((span[0],opening[0],0),(opening[1],span[1],1)):
                        if hi-lo>1e-12:
                            self._split_edge(cell,*face,opening[end])
                            self.metal_faces[face].append((lo,hi))

    def _polygon(self,shape):
        """Outline of a shape as a polygon, snapped to the grid.

        Polygon models carry about 0.1 nm of padding so that the painted cells include
        their edges. Snap vertices within 1e-4 of a cell (1 nm on a 10 um mesh) to the
        Yee face, or flat walls on a grid line would cut every cell beside them.
        """
        if shape.kind == "expression":
            shapely = self.shapely
            parts = [shapely.make_valid(shapely.Polygon(r[0],r[1:]))
                     for r in ([self._snapped(p) for p in rings] for rings in _traced(shape,self.grid))]
            return shapely.union_all(parts) if parts else shapely.Polygon()
        rings = [self._snapped(points) for points in outlines(shape,10*self.tol)]
        polygon = self.shapely.Polygon(rings[0],rings[1:])
        if not polygon.is_valid:
            raise ValueError("Metal polygon is invalid after grid-tolerance snapping.")
        return polygon

    def _snapped(self,points):
        points,grid = np.array(points,dtype=float),self.grid
        for k,(start,step) in enumerate(((grid.z_min,grid.dz),(grid.y_min,grid.dy))):
            faces = start + np.rint((points[:,k]-start)/step)*step
            points[:,k] = np.where(abs(points[:,k]-faces)<=self.tol,faces,points[:,k])
        return points

    def _paint(self):
        """Regions of the metal and of the dielectric / absorber objects, painted in order."""
        shapely = self.shapely
        metals,volumes,lossy = {},{},{}
        for index,(shape,material) in enumerate(zip(self.shapes,self.materials)):
            region = self._polygon(shape)
            if material in ("conductor","surface_impedance"):
                metals[index] = region
                continue
            cut = lambda group: {k:shapely.difference(v,region) for k,v in group.items()}  # noqa: E731
            lossy = cut(lossy)                  # every later object resets the loss of a lossy one
            if material == "lossy":
                lossy[index] = region
                continue
            volumes = cut(volumes)
            if material == "vacuum":            # also cut out of the metal painted before
                metals = cut(metals)
            else:
                volumes[index] = region
        g = self.grid
        box = shapely.box(g.z_min,g.y_min,g.z_max,g.y_max)
        inside = lambda group: {k:v for k,v in group.items()  # noqa: E731
                                if shapely.area(shapely.intersection(v,box))>0}
        metals = inside(metals)
        self.metal_ids = np.array(list(metals),dtype=int)
        self.metal_regions = np.array(list(metals.values()),dtype=object)
        self.metal = shapely.union_all(self.metal_regions) if metals else shapely.Polygon()
        self._tidy()
        cut = lambda group: inside({k:shapely.difference(v,self.metal) for k,v in group.items()})  # noqa: E731
        self.volumes,self.lossy = cut(volumes),cut(lossy)
        # dielectrics and absorbers also stop particles
        self.solids = {k:v for k,v in self.volumes.items() if self.materials[k] in ("dielectric","absorber")}
        self.solid = shapely.union_all([self.metal]+list(self.solids.values()))
        shapely.prepare(self.solid)

    def _tidy(self):
        """Drop slivers that one cell cannot hold: vacuum specks cut off by a wall that only just
        crosses a grid line are filled, and metal specks that split one side in two are shaved."""
        shapely,g = self.shapely,self.grid
        self.slivers = 0
        if self.metal.is_empty:
            return
        for _ in range(6):
            i,j,boxes = self._near(self.metal)
            vacuum = shapely.difference(boxes,self.metal)
            fill,shave = [],[]
            for a,b,box,vac in zip(i,j,boxes,vacuum):
                size = g.dz*g.dy
                parts = [q for q in shapely.get_parts(vac) if q.geom_type=="Polygon" and q.area>1e-11*size]
                if len(parts)>1:
                    parts.sort(key=lambda q:q.area)
                    if sum(q.area for q in parts[:-1]) <= .05*size:
                        fill += parts[:-1]
                        continue
                if len(parts)!=1:
                    continue
                inside = shapely.intersection(box,self.metal)
                for q in shapely.get_parts(inside):
                    if q.geom_type!="Polygon" or q.area>.02*size:
                        continue
                    zl,yl,zh,yh = q.bounds
                    touch = [abs(zl-self.z[a])<1e-12,abs(zh-self.z[a+1])<1e-12,
                             abs(yl-self.y[b])<1e-12,abs(yh-self.y[b+1])<1e-12]
                    if sum(touch)==1:           # a bump through the middle of one side
                        shave.append(q)
            if not fill and not shave:
                return
            self.slivers += len(fill)+len(shave)
            if fill:
                self.metal = shapely.union_all([self.metal]+fill)
            if shave:
                self.metal = shapely.difference(self.metal,shapely.union_all(shave))

    def _near(self,region):
        """Cells crossed by the outline of a region: indices and boxes."""
        shapely = self.shapely
        zlo,ylo,zhi,yhi = region.bounds
        iz = np.flatnonzero((self.z[:-1]<zhi)&(self.z[1:]>zlo))
        iy = np.flatnonzero((self.y[:-1]<yhi)&(self.y[1:]>ylo))
        i,j = (v.ravel() for v in np.meshgrid(iz,iy,indexing="ij"))
        boxes = shapely.box(self.z[i],self.y[j],self.z[i+1],self.y[j+1])
        shapely.prepare(region)
        mixed = shapely.intersects(region,boxes) & ~shapely.covers(region,boxes)
        return i[mixed],j[mixed],boxes[mixed]

    def owner(self,points):
        """Index of the metal object at (or nearest to) each point; the last painted one wins."""
        shapely = self.shapely
        points = shapely.points(np.atleast_2d(points))
        distance = np.array([shapely.distance(region,points) for region in self.metal_regions])
        near = distance <= distance.min(axis=0)+10*self.tol*1e-3
        return self.metal_ids[len(near)-1-np.argmax(near[::-1],axis=0)]

    def nearest_surface(self,points):
        """Distance to the nearest stopping surface, its object and its normal, for a few points."""
        depth,obj,normal = [],[],[]
        for p in points:
            i,j = self.index(p)
            best = (np.inf,0,np.zeros(2))
            for (a,b),k in (s for m in (i-1,i,i+1) for n in (j-1,j,j+1) for s in self.stops(m,n)):
                d = b-a
                t = np.clip(np.dot(p-a,d)/np.dot(d,d),0,1)
                r = np.linalg.norm(p-a-t*d)
                if r<best[0]:
                    best = (r,k,np.array([-d[1],d[0]])/np.linalg.norm(d))
            depth.append(best[0])
            obj.append(best[1])
            normal.append(best[2])
        return np.array(depth),np.array(obj),np.array(normal)

    def _surfaces(self):
        """Owner of every wall piece, and the dielectric / absorber faces that stop particles."""
        cells = list(self.walls)
        middle = [(a+b)/2 for cell in cells for a,b in self.walls[cell]]
        owners = iter(self.owner(np.array(middle))) if middle else iter(())
        self.wall_owner = {cell:[int(next(owners)) for _ in self.walls[cell]] for cell in cells}
        self.faces = defaultdict(list)
        shapely,g = self.shapely,self.grid
        for index,region in self.solids.items():
            for part in shapely.get_parts(region):
                if part.geom_type!="Polygon":
                    continue
                part = shapely.orient_polygons(part)
                for ring in (part.exterior,*part.interiors):
                    p = np.asarray(ring.coords)[::-1]       # vacuum on the left
                    for a,b in zip(p[:-1],p[1:]):
                        cuts = [np.array([0.,1.])]
                        for axis,nodes in enumerate((self.z,self.y)):
                            if b[axis]!=a[axis]:
                                t = (nodes-a[axis])/(b[axis]-a[axis])
                                cuts.append(t[(t>0)&(t<1)])
                        cuts = np.unique(np.concatenate(cuts))
                        for s,t in zip(cuts[:-1],cuts[1:]):
                            u,v = a+s*(b-a),a+t*(b-a)
                            if np.linalg.norm(v-u)<1e-13:
                                continue
                            d = (v-u)/np.linalg.norm(v-u)
                            for side in (1,-1):             # a face on a grid line belongs to both cells
                                q = (u+v)/2+side*1e-9*min(g.dz,g.dy)*np.array([-d[1],d[0]])
                                i,j = self.index(q)
                                if 0<=i<g.nz and 0<=j<g.ny and not any(
                                        f[0][0] is u for f in self.faces.get((i,j),())):
                                    self.faces[i,j].append(((u,v),index))

    def stops(self,i,j):
        """Surface pieces ((a, b), object) that stop particles in a cell."""
        return list(zip(self.walls.get((i,j),()),self.wall_owner.get((i,j),())))+self.faces.get((i,j),[])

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
        if self.solids:
            inside[inside] = ~self.shapely.contains_xy(self.solid,z[inside],y[inside])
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
        for index,region in self.solids.items():
            if self.shapely.contains_xy(region,*probe):
                return index+10
        return int(self.owner(probe)[0])+10
