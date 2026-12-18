"""One upright, gravity-supported workpiece at a time. All distances in metres."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tactile import TactileArray
from planar_tactile import PlanarArray
from task import DT, HZ, END, START, LIFT, smooth
from upright_shapes import inertia, mesh

# height along local X (world -Z), width across the grasp, depth along world Y.
SPAN = 0.06596434497181529
SIZES = {
    "box": (0.120, SPAN, 0.019),
    "hex": (0.120, SPAN, 0.038),
    "round": (0.120, SPAN, SPAN),
    "oct": (0.120, SPAN, 0.042),
    "round_s": (0.120, 0.0652, 0.0652),
    "round_l": (0.120, 0.0668, 0.0668),
    "cup": (0.120, SPAN, SPAN),
}
TINT = {
    "box": (0.02, 0.49, 0.48),
    "hex": (0.46, 0.20, 0.63),
    "round": (0.06, 0.34, 0.70),
    "oct": (0.73, 0.25, 0.15),
    "round_s": (0.17, 0.64, 0.87),
    "round_l": (0.15, 0.27, 0.64),
}
UPRIGHT = np.array([0.0, 2**-0.5, 0.0, -(2**-0.5)])
TABLE = (-0.63, 0.057, -0.0225)
TABLE_SIZE = (0.60, 0.57, 0.045)
# URDF IK solution for original side grasp with object centre at (-.60,.0568,.0455).
BASE_Q = np.array([0.0, -0.9621487632, 1.9232141663, -0.8044903445, 1.9369515735, -1.5330158408])
GRIP_Z = 0.060


def arm_at(offset):
    """Vertical FR5 wrist motion at fixed tool attitude, no model modification."""
    a, b = 0.425, 0.39501
    v, w = BASE_Q[1:3]
    x = a * np.cos(v) + b * np.cos(v + w)
    h = a * np.sin(v) + b * np.sin(v + w) - (GRIP_Z - 0.0455) - np.asarray(offset)
    r = np.arccos((x * x + h * h - a * a - b * b) / (2 * a * b))
    q = np.arctan2(h, x) - np.arctan2(b * np.sin(r), a + b * np.cos(r))
    return np.stack((q, r, BASE_Q[1:4].sum() - q - r), axis=-1)


def arm_path():
    # Fold the thumb clear of the table before lowering the empty hand to its reset pose.
    dz = [0.145 * (1 - smooth((k - 115) / 545)) + 0.040 * smooth((k - LIFT) * DT) for k in range(END)]
    return arm_at(dz).astype(np.float32)


def choose_object(pool, seed):
    # Complete contiguous cycles for the training and validation seed ranges.
    return pool[(int(seed) - 1) % len(pool)]


def upright_angle(q):
    # Magnitude of tilt from the initial upright axis, yaw is unconstrained.
    return float(
        np.degrees(np.arccos(np.clip(-Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()[2, 0], -1.0, 1.0)))
    )


def path_id(path):
    from pxr import Sdf, PhysicsSchemaTools

    return PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))


class _TableSupport:
    """A table reaction is support, never a tactile measurement. Reject arm-table contacts."""

    def install(self, stage):
        super().install(stage)
        self.table_id = path_id("/World/Table")

    def clear(self):
        super().clear()
        self.support_N = 0.0
        self.hit_table = False

    def _record(self, headers, contacts, anchors):
        try:
            robot = []
            for h in headers:
                if self.table_id not in (h.collider0, h.collider1):
                    robot.append(h)
                    continue
                if not (h.num_contact_data or h.num_friction_anchors_data):
                    continue
                if self._payload not in (h.actor0, h.actor1):
                    self.hit_table = True
                else:
                    for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                        self.support_N += abs(tuple(contacts[i].impulse)[2]) / self.dt
            if robot:
                super()._record(robot, contacts, anchors)
        except Exception as exc:
            self._error = str(exc)

    def read(self, tip_pose):
        self.last_support_N = self.support_N
        self.last_hit_table = self.hit_table
        return super().read(tip_pose)


class TableArray(_TableSupport,TactileArray):
    pass

class PlanarTableArray(_TableSupport,PlanarArray):
    pass

def _collision(prim, offset):
    from pxr import UsdPhysics, PhysxSchema

    UsdPhysics.CollisionAPI.Apply(prim)
    shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    shape.CreateRestOffsetAttr(0.0)
    shape.CreateContactOffsetAttr(offset)


def _stand(stage, name, pos, size):
    from pxr import UsdGeom, Gf

    table = UsdGeom.Cube.Define(stage, name)
    table.CreateSizeAttr(1.0)
    table.AddTranslateOp().Set(Gf.Vec3d(*pos))
    table.AddScaleOp().Set(Gf.Vec3f(*size))
    table.CreateDisplayColorPrimvar("constant").Set([(0.44, 0.49, 0.54)])
    _collision(table.GetPrim(), 0.00005)


def _payload(stage, kind, offset, material):
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from pxr import UsdGeom, UsdPhysics, PhysxSchema, Vt, Gf

    path = "/World/Item_" + kind
    p = UsdGeom.Xform.Define(stage, path)
    p.AddTranslateOp().Set(Gf.Vec3d(*park(kind)))
    p.AddOrientOp().Set(Gf.Quatf(*UPRIGHT.tolist()))
    body = p.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
    phys.CreateSleepThresholdAttr(0.0)
    phys.CreateSolverPositionIterationCountAttr(16)
    phys.CreateSolverVelocityIterationCountAttr(2)
    prop = UsdPhysics.MassAPI.Apply(body)
    prop.CreateMassAttr(0.015)
    prop.CreateCenterOfMassAttr(Gf.Vec3f(0))
    prop.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia(kind, *SIZES[kind], 0.015).tolist()))
    prop.CreatePrincipalAxesAttr(Gf.Quatf(1))
    geo = UsdGeom.Mesh.Define(stage, path + "/surface")
    vertices, tri = mesh(kind, *SIZES[kind])
    geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    geo.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri), 3, np.int32)))
    geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.ravel()))
    geo.CreateSubdivisionSchemeAttr("none")
    geo.CreateDisplayColorPrimvar("constant").Set([TINT[kind]])
    _collision(geo.GetPrim(), offset)
    UsdPhysics.MeshCollisionAPI.Apply(geo.GetPrim()).CreateApproximationAttr("convexHull")
    sim.bind_physics_material(path + "/surface", material, stage=stage)
    return RigidObject(RigidObjectCfg(prim_path=path, spawn=None))


def park(kind):
    return (-0.8 + 0.21 * list(SIZES).index(kind), 2.0, 0.5 * SIZES[kind][0] + 0.0001)


class Workbench:
    def __init__(self, env):
        import isaaclab.sim as sim

        self.env = env
        stage = env.ctx.stage
        _stand(stage, "/World/Table", TABLE, TABLE_SIZE)
        # Keep non-selected bodies outside the workspace on a separate rack.
        _stand(stage, "/World/Rack", (-0.17, 2.0, -0.025), (1.60, 0.5, 0.05))
        self.items = {}
        for kind in env.cfg.objects:
            if kind == "cup":
                from cup_model import CupBench
                cup_bench=CupBench(env,parked=park(kind))
                self.cup_vertices=cup_bench.vertices
                self.items[kind]=env.box
                continue
            path = "/World/Material_" + kind
            mat = sim.RigidBodyMaterialCfg(static_friction=1.1, dynamic_friction=1.0)
            mat.func(path, mat)
            self.items[kind] = _payload(stage, kind, env.tactile.object_offset_m, path)
        self.kind = env.cfg.objects[0]
        env.tactile._payload="/World/Item_" + self.kind
        env.box = self.items[self.kind]

    def select(self, seed):
        e = self.env
        if seed is None:
            seed = e.np_random.integers(1, 2**31)
        self.kind = choose_object(e.cfg.objects, seed)
        for name, item in self.items.items():
            item.reset()
            if name != self.kind:
                item.write_root_state_to_sim(e.target.new_tensor([[*park(name), *UPRIGHT, *([0.0] * 6)]]))
        e.box = self.items[self.kind]
        if self.kind == "cup":
            from cup_model import CupBench
            self.vertices=self.cup_vertices
            CupBench.select(self,seed)
            return
        e.view = e.box.root_physx_view
        e.tactile._payload = path_id("/World/Item_" + self.kind)
        e.orig_mass = e.view.get_masses().clone().fill_(0.015)
        e.orig_inertia = e.target.new_tensor(
            [np.diag(inertia(self.kind, *SIZES[self.kind], 0.015)).ravel().tolist()]
        )
        e.orig_material = e.view.get_material_properties().clone()
        self.support_history = []
        self.table_ticks = 0
        self.hand_table_ticks = 0
        self.max_tilt = 0.0
        self.hold_min_gap = 1e3
        self.initial_tilt = self.initial_support = 0.0
        self.initial_gap = 0.0
        self.hold_table_ticks = 0
        self.vertices = mesh(self.kind, *SIZES[self.kind])[0]

    def place(self):
        e = self.env
        p = e.home.cpu().numpy()
        R = Rotation.from_quat(p[[4, 5, 6, 3]])
        pos = p[:3] + R.apply(e.case["center_m"])
        e.offset[2] = 0.0
        pos[:2] += e.offset[:2]
        pos[2] = SIZES[self.kind][0] / 2 + 0.0001
        e.nominal = R.inv().apply(pos - p[:3])
        e.pos = e.target.new_tensor([pos.tolist()])
        e.rot = e.target.new_tensor([UPRIGHT.tolist()])
        e.box.write_root_state_to_sim(e.target.new_tensor([[*pos, *UPRIGHT, *([0.0] * 6)]]))

    def tick(self, obj, k):
        e = self.env
        self.support = e.tactile.last_support_N
        self.table_ticks += int(self.support > 0.001)
        self.hand_table_ticks += int(e.tactile.last_hit_table)
        rot = Rotation.from_quat(obj[[4, 5, 6, 3]]).as_matrix()
        self.tilt = float(np.degrees(np.arccos(np.clip(-rot[2, 0], -1.0, 1.0))))
        self.gap = float((obj[2] + np.min(self.vertices @ rot[2])) * 1000.0)
        self.max_tilt = max(self.max_tilt, self.tilt)
        if k < START:
            self.support_history.append(self.support)
        if k >= LIFT + HZ:
            self.hold_min_gap = min(self.hold_min_gap, self.gap)
            self.hold_table_ticks += int(self.support > 0.001)

    def check_start(self):
        self.initial_support = float(np.mean(self.support_history[-20:]))
        self.initial_tilt = self.tilt
        self.initial_gap = self.gap
        if (
            self.initial_support < 0.5 * self.env.mass * 9.81
            or self.initial_tilt > 1.0
            or abs(self.gap) > 0.3
        ):
            raise RuntimeError(
                f"Invalid start {self.kind}: support={self.initial_support}, tilt={self.tilt}, gap={self.gap}"
            )

    def stats(self):
        return dict(
            object_kind=self.kind,
            dimensions_m=list(SIZES[self.kind]),
            initial_tilt_deg=self.initial_tilt,
            initial_table_force_N=self.initial_support,
            initial_clearance_mm=self.initial_gap,
            hold_table_ticks=self.hold_table_ticks,
            max_tilt_deg=self.max_tilt,
            table_ticks=self.table_ticks,
            hand_table_ticks=self.hand_table_ticks,
            clearance_mm=self.gap,
            hold_min_clearance_mm=self.hold_min_gap if self.hold_min_gap < 1e3 else None,
        )
