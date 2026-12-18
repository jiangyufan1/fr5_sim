"""CPU PhysX readout for one FR5/Aero hand and a rigid payload.

Each taxel is a convex piece of the original pad. Read once after each physics
step with the five distal link poses. Forces act on the hand, in newtons.
"""

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from settings import FINGERS, PAD_M, THUMB_PAD_M

if __package__:
    from .task import DEFAULT_COLS, DEFAULT_ROWS, DT, PAD_DYNAMIC, PAD_STATIC, contact_offsets_m
else:
    from task import DEFAULT_COLS, DEFAULT_ROWS, DT, PAD_DYNAMIC, PAD_STATIC, contact_offsets_m


def _grid(rows, cols):
    """X runs along columns, Z along rows, increasing from the lower left."""
    # Keep all four corner regions nonempty even on dense rectangular grids.
    near = np.maximum(0.0, 1.0 - 2.0 / np.array([cols, rows]))
    scale = 0.86 / max(0.86, np.linalg.norm(near))
    for row in range(rows):
        for col in range(cols):
            x, z = scale * np.array([(2 * col + 1 - cols) / cols, (2 * row + 1 - rows) / rows])
            dx, dz = scale / cols, scale / rows
            left = x - dx if col else -1.0
            right = x + dx if col + 1 < cols else 1.0
            low = z - dz if row else -1.0
            high = z + dz if row + 1 < rows else 1.0
            planes = np.array([[1, 0, 0, -right], [-1, 0, 0, left], [0, 0, 1, -high], [0, 0, -1, low]])
            # In a clipped corner, choose a point strictly inside both the
            # rectangle and the sampled ellipsoid, retaining the 3x3 centers.
            p = np.array([x, 0.0, z])
            closest = np.clip(np.zeros(3), (left, 0.0, low), (right, 0.0, high))
            while p @ p > 0.95**2:
                p = (p + closest) / 2
            yield p, planes


def _frames(params, grid):
    radii, center = np.asarray(params)
    unit = np.array([p for p, _ in grid])
    unit[:, 1] = -np.sqrt(1.0 - (unit * unit).sum(1))
    ez = -unit / radii
    ez /= np.linalg.norm(ez, axis=1, keepdims=True)
    ex = np.array([1.0, 0.0, 0.0]) - ez[:, :1] * ez
    ex /= np.linalg.norm(ex, axis=1, keepdims=True)
    return center + radii * unit, np.stack((ex, np.cross(ez, ex), ez), axis=1)


def _pieces(cloud, params, grid):
    """Cut the actual USD hull, so the array covers the original volume."""
    radii, center = np.asarray(params)
    hull = ConvexHull((cloud - center) / radii)
    volume = 0.0
    parts = []
    for p, planes in grid:
        cut = HalfspaceIntersection(np.vstack((hull.equations, planes)), p)
        pts = np.unique(np.round(cut.intersections, 9), axis=0)
        tri = ConvexHull(pts)
        v = (pts * radii + center).astype(np.float32)
        faces = tri.simplices.copy().astype(np.int32)
        a, b, c = v[faces].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * tri.equations[:, :3]).sum(1) < 0
        faces[flip] = faces[flip, ::-1]
        parts.append((v, faces))
        volume += tri.volume
    if abs(volume / hull.volume - 1) > 1e-6:
        raise RuntimeError("Partition changed the pad volume")
    return parts


def _install_pad(stage, parent, params, grid, material, pad_offset_m, *, parts=None):
    import isaaclab.sim as sim
    from pxr import UsdGeom, Gf, Vt, Sdf, UsdPhysics

    ref = stage.GetPrimAtPath(parent + "/sensor")
    if not ref or not ref.IsActive():
        raise RuntimeError(f"Missing or already partitioned sensor on {parent}")
    if parts is None:
        cloud = np.asarray(UsdGeom.Mesh(ref).GetPointsAttr().Get(), dtype=float)
        parts = _pieces(cloud, params, grid)
    ref.SetActive(False)
    for i, (v, faces) in enumerate(parts):
        path = f"{parent}/cell_{i}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateDisplayColorPrimvar("constant").Set([(0.95, 0.18 + 0.08 * (i % 2), 0.03)])
        mesh.CreateExtentAttr([Gf.Vec3f(*x.tolist()) for x in (v.min(0), v.max(0))])
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        for k, dist in (("contactOffset", pad_offset_m), ("restOffset", 0.0)):
            prim.CreateAttribute("physxCollision:" + k, Sdf.ValueTypeNames.Float, custom=False).Set(dist)
        sim.bind_physics_material(path, material, stage=stage)


class TactileArray:
    """Force axes are rows of axes[finger, row, col] in the distal link frame.

    +Z points inward. A real contact on the back half or any payload contact
    outside the pads flags the whole step. Use only with the CPU physics backend.
    """

    def __init__(
        self, rows=DEFAULT_ROWS, cols=DEFAULT_COLS, dt=DT, *, object_path="/World/Box",
        root="/World/FR5_Aero", pad_combine="average"
    ):
        self.pad_offset_m, self.object_offset_m = contact_offsets_m(rows, cols)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Physics timestep must be finite and positive")
        self.rows, self.cols, self.dt = int(rows), int(cols), float(dt)
        self.pad_combine = pad_combine
        self._grid = tuple(_grid(self.rows, self.cols))
        self._parents = [f"{root}/right_{f}_distal_link" for f in FINGERS]
        self._pads = [THUMB_PAD_M if f == "thumb" else PAD_M for f in FINGERS]
        self._mid_y = np.array([p[1][1] for p in self._pads])
        self._payload = object_path
        self._index = {
            f"{parent}/cell_{i}": (f, i)
            for f, parent in enumerate(self._parents)
            for i in range(len(self._grid))
        }
        centers, axes = zip(*(_frames(p, self._grid) for p in self._pads))
        shape = (len(FINGERS), self.rows, self.cols, 3)
        self.centers = np.stack(centers).reshape(shape)
        self.axes = np.stack(axes).reshape(*shape, 3)
        self._impulse = np.zeros((len(FINGERS), len(self._grid), 3))
        # Retain positions until post-step poses arrive. No history across steps.
        capacity = 32 * len(self._index)
        self._points = np.empty((capacity, 3))
        self._finger = np.empty(capacity, dtype=np.intp)
        self._sub = None
        self.clear()

    _build_pad = staticmethod(_install_pad)

    def install(self, stage):
        """Call after spawning the robot and payload but before ctx.reset()."""
        import carb
        import isaaclab.sim as sim
        from pxr import PhysxSchema, UsdPhysics, PhysicsSchemaTools, Sdf

        if not stage.GetPrimAtPath(self._payload).HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Expected a rigid payload at {self._payload}")
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
        mat = sim.RigidBodyMaterialCfg(
            static_friction=PAD_STATIC,
            dynamic_friction=PAD_DYNAMIC,
            friction_combine_mode=self.pad_combine,
            compliant_contact_stiffness=3500.0,
            compliant_contact_damping=8.0,
        )
        path = "/World/TactileMaterial"
        mat.func(path, mat)
        actual = stage.GetPrimAtPath(path).GetAttribute("physxMaterial:frictionCombineMode").Get()
        if actual != self.pad_combine:
            raise RuntimeError(f"Unexpected pad friction combination: {actual}")
        for parent, params in zip(self._parents, self._pads):
            self._build_pad(stage, parent, params, self._grid, path, self.pad_offset_m)
        # Resolve once. PhysX returns integer SdfPath handles on every step.
        encode = PhysicsSchemaTools.sdfPathToInt
        self._payload = encode(Sdf.Path(self._payload))
        self._index = {encode(Sdf.Path(k)): v for k, v in self._index.items()}

    def subscribe(self):
        """Subscribe after ctx.reset(). Keep the subscription until shutdown."""
        from omni.physx import get_physx_simulation_interface

        if isinstance(self._payload, str) or self._sub is not None:
            raise RuntimeError("Install once before subscribing once")
        self.clear()
        self._sub = get_physx_simulation_interface().subscribe_full_contact_report_events(self._record)

    def _record(self, headers, contacts, anchors):
        try:
            for h in headers:
                if h.actor0 == self._payload:
                    shape, sign = h.collider1, -1.0
                elif h.actor1 == self._payload:
                    shape, sign = h.collider0, 1.0
                else:
                    continue
                n, m = h.num_contact_data, h.num_friction_anchors_data
                if not (n or m):
                    continue
                key = self._index.get(shape)
                if key is None:
                    self._bad = True
                    continue
                if self._count + n + m > len(self._points):
                    raise OverflowError("Too many contact points for one physics step")
                net = np.zeros(3)
                # Anchor count and positions are independent of normal contacts.
                for buf, start, length in (
                    (contacts, h.contact_data_offset, n),
                    (anchors, h.friction_anchors_offset, m),
                ):
                    for i in range(start, start + length):
                        sample = buf[i]
                        net += tuple(sample.impulse)
                        self._points[self._count] = tuple(sample.position)
                        self._finger[self._count] = key[0]
                        self._count += 1
                self._impulse[key] += sign * net
        except Exception as exc:
            # Kit swallows exceptions in callbacks. Surface them to the caller.
            self._error = str(exc)

    def read(self, tip_pose):
        """Consume one physics step. tip_pose is [5,7] in world xyz + wxyz order."""
        try:
            if self._error is not None:
                raise RuntimeError(f"Invalid PhysX contact report: {self._error}")
            pose = np.asarray(tip_pose, dtype=float)
            if pose.shape != (5, 7) or not np.isfinite(pose).all():
                raise ValueError("Expected five finite world poses [xyz, wxyz]")
            rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
            if not self._count:
                return np.zeros(self.centers.shape), self._bad
            f = self._finger[: self._count]
            delta = self._points[: self._count] - pose[f, :3]
            y_local = np.einsum("ij,ij->i", delta, rot[f, :, 1])
            local = (self._impulse @ rot).reshape(self.centers.shape)
            force = np.einsum("...ij,...j->...i", self.axes, local) / self.dt
            if not np.isfinite(force).all() or not np.isfinite(y_local).all():
                raise FloatingPointError("Nonfinite contact data")
            return force, self._bad or bool(np.any(y_local >= self._mid_y[f]))
        finally:
            self.clear()

    def clear(self):
        self._count = 0
        self._error = None
        self._bad = False
        self._impulse.fill(0.0)

    def close(self):
        self._sub = None
        self.clear()
