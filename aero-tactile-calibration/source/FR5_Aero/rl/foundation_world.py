"""Rigid-body geometry and conservative exchange of foundation contact wrenches.

SI units. State rows are [xyz, wxyz, v_origin_world, omega_world].
Position and linear velocity must refer to the same origin, not to a displaced
center of mass. Grid order: index, middle, ring, pinky, thumb.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


# Rows of sensor basis in the distal link. +Z points into the pad.
BASIS = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
PAD_ORIGIN = np.array([[0., -.013, .014]] * 4 + [[0., -.0195, .015]])


def _array(x, shape, name):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} of shape {shape}")
    return a


def _rotation(state):
    return Rotation.from_quat(state[..., [4, 5, 6, 3]]).as_matrix()


def _frame(tip):
    R = _rotation(tip)
    origin = tip[:, :3] + np.einsum("fij,fj->fi", R, PAD_ORIGIN)
    return origin, BASIS @ R.transpose(0, 2, 1)


class ConvexPadContact:
    """Depth along the pad normal for a *convex solid*, not Euclidean distance.

    Use convex pieces for hollow bodies. The reference sampling plane is also
    the common application plane for the two reactions.
    """

    def __init__(self, vertices):
        v = np.asarray(vertices, dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError("Expected finite Nx3 solid vertices")
        hull = ConvexHull(v)
        planes = hull.equations
        # Only round for deduplication. Preserve full precision in the geometry.
        _, keep = np.unique(planes.round(12), axis=0, return_index=True)
        self.normals = planes[keep, :3].copy()
        self.offsets = planes[keep, 3].copy()

        # Only a cuboid has a rectangular silhouette and a single flat exit
        # plane for every axis-aligned face. Do not approximate other hulls
        # by their bounding boxes (e.g., an octagonal or round prism).
        self.corners = None
        if len(hull.vertices) == 8 and len(keep) == 6:
            dots = np.abs(self.normals @ self.normals.T)
            if (np.all((dots < 1.e-7) | (dots > 1.-1.e-12))
                    and np.all((dots > 1.-1.e-12).sum(axis=1) == 2)):
                self.corners = v[hull.vertices].copy()

    def sample_cells(self, layer, tip_state, obj_state):
        """Sample at clipped area centroids for parallel, aligned cuboids.

        Only compensate very small alignment errors from float32 poses.
        Oblique contacts use the original midpoint rule. With a mixed set
        of fingers the latter retain fractions of one and their own depths.
        """
        if self.corners is None:
            return (*self.sample(layer.xy, tip_state, obj_state), None)
        tip = _array(tip_state, (5, 13), "tip_state")
        obj = _array(obj_state, (13,), "obj_state")
        origins, bases = _frame(tip)
        rot = _rotation(obj)
        normals = self.normals @ rot.T
        proj = bases @ normals.T
        # Unit basis rows must each align with a distinct pair of box faces.
        aligned = (np.max(np.abs(proj), axis=2) > 1.-5.e-11).all(1)
        if not aligned.any():
            return (*self.sample(layer.xy, tip, obj), None)
        if __package__:
            from .foundation import clip_rectangle
        else:
            from foundation import clip_rectangle
        world = self.corners @ rot.T + obj[:3]
        uvw = (world[None] - origins[:, None]) @ bases.transpose(0,2,1)
        lo, hi = uvw.min(axis=1), uvw.max(axis=1)
        center = (hi[:,:2] + lo[:,:2]) * .5
        size = hi[:,:2] - lo[:,:2]
        fraction, xy = clip_rectangle(layer, center, size)
        # A different finger may see the very same box at an oblique angle.
        fraction[~aligned] = 1.
        xy[~aligned] = layer.xy[~aligned]
        fraction[aligned & ((hi[:,2] <= 0.) | (lo[:,2] > 0.))] = 0.
        depth, velocity, points = self.sample(xy, tip, obj)
        depth[fraction <= 0.] = 0.
        return depth, velocity, points, fraction

    def sample(self, xy, tip_state, obj_state):
        """Return (penetration in m, object-minus-pad local velocity, world xyz)."""
        uv = np.asarray(xy, dtype=np.float64)
        if (uv.ndim != 4 or uv.shape[0] != 5 or uv.shape[-1] != 2
                or not uv.size or not np.isfinite(uv).all()):
            raise ValueError("Expected a finite (5,H,W,2) pad grid")
        tip = _array(tip_state, (5, 13), "tip_state")
        obj = _array(obj_state, (13,), "obj_state")
        origins, bases = _frame(tip)
        coords = uv.reshape(5, -1, 2)
        offsets = coords @ bases[:, :2, :]
        points = origins[:, None] + offsets
        # Relative twist at the pad center, translated to each grid point.
        dw = obj[10:] - tip[:, 10:]
        v0 = (obj[7:10] - tip[:, 7:10]
              + np.cross(obj[10:], origins - obj[:3])
              - np.cross(tip[:, 10:], origins - tip[:, :3]))
        vel = (v0[:, None] + np.cross(dw[:, None], offsets)) @ bases.transpose(0, 2, 1)

        # Plane inequality in sensor coordinates: a*x+b*y+c*t+s <= 0.
        # If t=0 is outside any plane, no compression. Otherwise the first
        # outward crossing is the minimum upper bound over planes with c>0.
        n = self.normals @ _rotation(obj).T
        s = (origins - obj[:3]) @ n.T + self.offsets
        abc = bases @ n.T
        extents = np.maximum(np.abs(uv.min((1, 2))), np.abs(uv.max((1, 2))))
        margin = np.einsum("fi,fip->fp", extents, np.abs(abc[:, :2]))
        depth = np.zeros(coords.shape[:2], dtype=float)
        eps = 1.e-12
        for f in np.flatnonzero((s - margin <= eps).all(1)):
            u, v = coords[f].T
            a, b, c = abc[f]
            high = s[f] + margin[f]
            low = s[f] - margin[f]
            inside = np.ones(len(u), dtype=bool)
            for j in np.flatnonzero(high > eps):
                inside &= (a[j]*u + b[j]*v + s[f,j]) <= eps
            if not inside.any():
                continue
            # Prune planes whose best possible depth exceeds another plane's
            # worst depth on the entire grid. This matters for round prisms.
            exit_face = c > 1.e-12
            upper = np.min(-low[exit_face] / c[exit_face])
            candidates = exit_face & (-high <= c * upper + eps)
            limits = np.full(len(u), np.inf)
            for j in np.flatnonzero(candidates):
                np.minimum(limits, -(a[j]*u + b[j]*v + s[f,j]) / c[j], out=limits)
            depth[f, inside] = np.maximum(0., limits[inside])
        shape = uv.shape[:-1]
        return depth.reshape(shape), vel.reshape(*shape, 3), points.reshape(*shape, 3)


def wrenches(node_N, world_points, tip_state, tip_com, obj_com):
    """Convert local nodal forces on pads to world forces and COM torques.

    Do not multiply by area here. Each node already contains force in N.
    The opposing wrench on the object is transported to its own center of mass.
    """
    tip = _array(tip_state, (5, 13), "tip_state")
    com = _array(tip_com, (5, 3), "tip_com")
    obj = _array(obj_com, (3,), "obj_com")
    forces = np.asarray(node_N, dtype=np.float64)
    if (forces.ndim != 4 or forces.shape[0] != 5 or forces.shape[-1] != 3
            or not np.isfinite(forces).all()):
        raise ValueError("Expected finite (5,H,W,3) forces")
    points = _array(world_points, forces.shape, "world_points").reshape(5, -1, 3)
    _, bases = _frame(tip)
    world = forces.reshape(5, -1, 3) @ bases
    finger_F = world.sum(1)
    finger_M = np.cross(points - com[:, None], world).sum(1)
    object_F = -finger_F.sum(0)
    object_M = -(finger_M + np.cross(com - obj, finger_F)).sum(0)
    return finger_F, finger_M, object_F, object_M
