"""Open cylindrical paper cup, rigid proxy. +X points down. Lengths in metres."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from upright import Workbench, TABLE, TABLE_SIZE, UPRIGHT, _stand, _collision, path_id, SPAN

RADIUS = SPAN / 2
HEIGHT = 0.120
INNER = RADIUS - 0.0007
BASE = 0.002
RIM = 0.001
DRY_G = 12.0
SIDES = 96
SECTORS = 32
CUP = "/World/PaperCup"
MAT = "/World/PaperMaterial"


def ring(x, radius, a):
    return np.stack((np.full_like(a, x), radius * np.cos(a), radius * np.sin(a)), axis=1)


def solids():
    # Each arc is a small convex wall component. A single hull would close the mouth.
    a = np.linspace(0, 2 * np.pi, SIDES + 1)
    h = HEIGHT / 2
    for i in range(SECTORS):
        arc = a[i * SIDES // SECTORS : (i + 1) * SIDES // SECTORS + 1]
        yield f"wall_{i:02d}", np.concatenate([ring(x, r, arc) for x in (-h, h) for r in (RADIUS, INNER)])
    yield "bottom", np.vstack([ring(x, INNER, a[:-1]) for x in (h - BASE, h)])
    # Ring of convex sectors, with inner edge flush with the inner bore.
    for i in range(SECTORS):
        arc = a[i * SIDES // SECTORS : (i + 1) * SIDES // SECTORS + 1]
        yield (
            f"rim_{i:02d}",
            np.concatenate([ring(x, r, arc) for x in (-h, -h + BASE) for r in (RADIUS, RADIUS + RIM)]),
        )


def triangles(v):
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    p = v[f]
    flip = (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * hull.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    return f.astype(np.int32)


def moments(m):
    # 80% uniform shell + 10% base disc + 10% rolled rim, equal offsets give centred dry COM.
    def annulus(w, outer, inner, height, offset):
        axial = w * (outer**2 + inner**2) / 2
        transverse = axial / 2 + w * (height**2 / 12 + offset**2)
        return np.array([axial, transverse, transverse])

    return (
        annulus(m * 0.8, RADIUS, INNER, HEIGHT, 0)
        + annulus(m * 0.1, INNER, 0, BASE, (HEIGHT - BASE) / 2)
        + annulus(m * 0.1, RADIUS + RIM, RADIUS, BASE, (HEIGHT - BASE) / 2)
    )


class CupBench(Workbench):
    def __init__(self, e, parked=None):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim
        from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, Vt

        self.env = e
        stage = e.ctx.stage
        if parked is None:
            _stand(stage, "/World/Table", TABLE, TABLE_SIZE)
        e.tactile._payload = CUP
        self.kind = "paper_cup"
        cfg = sim.RigidBodyMaterialCfg(
            static_friction=e.cfg.static_friction[0], dynamic_friction=e.cfg.friction[0]
        )
        cfg.func(MAT, cfg)
        obj = UsdGeom.Xform.Define(stage, CUP)
        obj.AddTranslateOp().Set(Gf.Vec3d(*(parked if parked is not None else (-0.68, 0.19, HEIGHT / 2 + 0.0001))))
        obj.AddOrientOp().Set(Gf.Quatf(*UPRIGHT.tolist()))
        body = obj.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        phys.CreateSleepThresholdAttr(0.0)
        phys.CreateSolverPositionIterationCountAttr(16)
        phys.CreateSolverVelocityIterationCountAttr(2)
        prop = UsdPhysics.MassAPI.Apply(body)
        m = DRY_G * 0.001
        prop.CreateMassAttr(m)
        prop.CreateCenterOfMassAttr(Gf.Vec3f(0))
        prop.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments(m).tolist()))
        prop.CreatePrincipalAxesAttr(Gf.Quatf(1))
        allv = []
        for name, v in solids():
            allv.append(v)
            path = CUP + "/" + name
            geo = UsdGeom.Mesh.Define(stage, path)
            geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
            f = triangles(v)
            geo.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
            geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
            geo.CreateSubdivisionSchemeAttr("none")
            geo.CreateDisplayColorPrimvar("constant").Set([(0.97, 0.94, 0.84)])
            _collision(geo.GetPrim(), e.tactile.object_offset_m)
            UsdPhysics.MeshCollisionAPI.Apply(geo.GetPrim()).CreateApproximationAttr("convexHull")
            sim.bind_physics_material(path, MAT, stage=stage)
        self.vertices = np.unique(np.concatenate(allv), axis=0)
        e.box = RigidObject(RigidObjectCfg(prim_path=CUP, spawn=None))

    def save_usd(self, path):
        from pxr import Usd, Sdf, UsdGeom, Gf

        source = self.env.ctx.stage.Flatten()
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.DefinePrim("/World", "Xform")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        for prim in (CUP, MAT):
            Sdf.CopySpec(source, Sdf.Path(prim), stage.GetRootLayer(), Sdf.Path(prim))
        stage.GetPrimAtPath(CUP).GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, HEIGHT / 2))
        stage.GetRootLayer().Save()
        s = Usd.Stage.Open(str(path))
        assert sum(c.GetTypeName() == "Mesh" for c in s.GetPrimAtPath(CUP).GetChildren()) == 2 * SECTORS + 1

    def select(self, seed):
        e = self.env
        e.view = e.box.root_physx_view
        e.tactile._payload = path_id(CUP)
        # AeroGrasp scales both from the 15 g reference used by the trained task.
        m = e.case["mass_kg"]
        e.orig_mass = e.view.get_masses().clone().fill_(m)
        e.orig_inertia = e.target.new_tensor([np.diag(moments(m)).ravel().tolist()])
        e.orig_material = e.view.get_material_properties().clone()
        self.support_history = []
        self.table_ticks = self.hand_table_ticks = self.hold_table_ticks = 0
        self.max_tilt = self.initial_tilt = self.initial_support = self.initial_gap = 0.0
        self.hold_min_gap = 1e4

    def place(self):
        e = self.env
        p = e.home.cpu().numpy()
        rot = Rotation.from_quat(p[[4, 5, 6, 3]])
        pos = p[:3] + rot.apply(e.case["center_m"])
        pos[2] = HEIGHT / 2 + 0.0001
        e.nominal = rot.inv().apply(pos - p[:3])
        e.box.write_root_state_to_sim(e.target.new_tensor([[*pos, *UPRIGHT, *([0.0] * 6)]]))

    def stats(self):
        return dict(
            object_kind=self.kind,
            dimensions_m=[HEIGHT, SPAN, SPAN],
            initial_table_force_N=self.initial_support,
            initial_tilt_deg=self.initial_tilt,
            initial_clearance_mm=self.initial_gap,
        )
