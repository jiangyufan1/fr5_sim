"""Flat-pad variant. Same (5,10,6,3) N interface as the historical array.

The sensitive plane faces -Y in each distal link. Taxel axes are +X, -Z,
+Y (right handed, compression positive). Contact and friction impulses are
also available separately for diagnostics only. No synthesized sensor noise.
"""
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .tactile import TactileArray, _install_pad
else:
    from tactile import TactileArray, _install_pad

BASIS = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
QUADS = np.array([[0,1,2,3],[4,7,6,5],[0,4,5,1],[3,2,6,7],[0,3,7,4],[1,5,6,2]],np.int32)
FACES = QUADS[:,[[0,1,2],[0,2,3]]].reshape(-1,3)


def blocks(params, rows, cols):
    (x, y, z), center = params
    xs = np.linspace(-x, x, cols+1)
    zs = np.linspace(-z, z, rows+1)
    for lo, hi in zip(zs[:-1],zs[1:]):
        for left,right in zip(xs[:-1],xs[1:]):
            pts = [[a,b,c] for b in (-y,0.) for a,c in
                   ((left,lo),(right,lo),(right,hi),(left,hi))]
            yield (np.asarray(pts)+center).astype(np.float32), FACES


class PlanarArray(TactileArray):
    def __init__(self, *args, surface="continuous", **kwargs):
        if surface not in ("continuous", "tiles"):
            raise ValueError("Expected a continuous face or individual tile colliders")
        super().__init__(*args, **kwargs)
        self.surface = surface
        self.axes[...] = BASIS
        self.pitch = np.array([[2*x/self.cols,2*z/self.rows] for (x,_,z),_ in self._pads])
        self.origins = np.array([np.subtract(c,r) for r,c in self._pads])
        row,col = np.indices((self.rows,self.cols))
        self.centers[...] = self.origins[:,None,None,:]
        self.centers[...,0] += (col+.5)*self.pitch[:,0,None,None]
        self.centers[...,2] += (row+.5)*self.pitch[:,1,None,None]
        if surface == "continuous":
            self._index = {f"{p}/cell_0": (i,0) for i,p in enumerate(self._parents)}
        n = len(self._points)
        self._raw = np.empty((n,3))
        self._kinds = np.empty(n,dtype=np.intp)
        self._cells = np.empty(n,dtype=np.intp)
        self._parts = np.zeros((2,)+self.centers.shape)
        self.normal_N, self.friction_N = self._parts
        self.edge = np.zeros(5,dtype=bool)

    def _build_pad(self, stage, parent, params, grid, material, pad_offset_m):
        from pxr import UsdGeom
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(parent+"/sensor"))
        pts = np.asarray(mesh.GetPointsAttr().Get())
        full = list(blocks(params,1,1))
        # Check the actual asset. Never silently calibrate a curved mesh.
        if pts.shape != (8,3) or not np.allclose(pts,full[0][0],rtol=0,atol=1e-8):
            raise ValueError("PlanarArray requires fr5_aero_planar.usd")
        parts = full if self.surface == "continuous" else list(blocks(params,self.rows,self.cols))
        _install_pad(stage,parent,params,grid,material,pad_offset_m,parts=parts)

    def _record(self, headers, contacts, anchors):
        try:
            for h in headers:
                if h.actor0 == self._payload:
                    shape, sign = h.collider1,-1.
                elif h.actor1 == self._payload:
                    shape, sign = h.collider0,1.
                else:
                    continue
                n,m = h.num_contact_data,h.num_friction_anchors_data
                if not (n or m):
                    continue
                key = self._index.get(shape)
                if key is None:
                    if getattr(self,'enabled',False) and hasattr(self,'nonpad_trace'):
                        from shell_query import proximity
                        near,gap,imp=proximity(h,contacts,anchors)
                        self.nonpad_trace.append([self.micro_tick,int(shape),gap,imp,int(near)])
                        if near:continue
                    self._bad = True
                    continue
                if self._count+n+m > len(self._points):
                    raise OverflowError("Too many contact records in one step")
                for kind,(buf,start,count) in enumerate(((contacts,h.contact_data_offset,n),
                                                         (anchors,h.friction_anchors_offset,m))):
                    for k in range(start,start+count):
                        j = self._count
                        self._points[j] = tuple(buf[k].position)
                        self._raw[j] = tuple(buf[k].impulse)
                        self._raw[j] *= sign
                        self._kinds[j] = kind
                        self._finger[j],self._cells[j] = key
                        self._count += 1
        except Exception as exc:
            self._error = str(exc)

    def read(self, tip_pose):
        try:
            if self._error is not None:
                raise RuntimeError(self._error)
            pose = np.asarray(tip_pose,float)
            if pose.shape != (5,7) or not np.isfinite(pose).all():
                raise ValueError("Expected five finite world poses [xyz, wxyz]")
            self._parts.fill(0.)
            self.edge.fill(False)
            n = self._count
            if n:
                f = self._finger[:n]
                r = Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()[f]
                pos = np.einsum("ni,nij->nj", self._points[:n]-pose[f,:3],r)
                vec = np.einsum("ni,nij->nj",self._raw[:n],r) @ BASIS.T / self.dt
                if not np.isfinite(pos).all() or not np.isfinite(vec).all():
                    raise FloatingPointError("Nonfinite sensor record")
                uv = (pos-self.origins[f])[:,[0,2]]/self.pitch[f]
                if self.surface == "continuous":
                    # A continuous plane has no internal collision edges. Route
                    # each actual contact/anchor once, independently of probe ID.
                    col = np.clip(np.floor(uv[:,0]).astype(int),0,self.cols-1)
                    row = np.clip(np.floor(uv[:,1]).astype(int),0,self.rows-1)
                else:
                    row,col = divmod(self._cells[:n],self.cols)
                kind = self._kinds[:n]
                np.add.at(self._parts,(kind,f,row,col),vec)
                # Keep edge signals in the output but flag side loads. Do not
                # discard tangential components of oblique contact impulses.
                outside = ((uv < -1e-3)|(uv > [self.cols+.001,self.rows+.001])).any(1)
                high_angle = (kind==0)&(vec[:,2]<.707*np.linalg.norm(vec,axis=1))
                self.edge[f[(outside|high_angle)&(np.linalg.norm(vec,axis=1)>1e-6)]] = True
                self._bad |= bool(np.any(pos[:,1]>=self._mid_y[f]) or self.edge.any())
                self._observe_events(f,row,col,vec)
            return self.normal_N+self.friction_N, self._bad
        finally:
            self.clear()

    def _observe_events(self,f,row,col,vec):
        """Optional bench diagnostics. Probe identity is never a readout input."""
