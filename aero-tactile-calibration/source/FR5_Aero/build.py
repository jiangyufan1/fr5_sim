"""Generate a single fixed-base articulation. Use tendon.py at runtime for the hand."""

from pathlib import Path
import math
import xml.etree.ElementTree as ET
import mujoco as mj
from scipy.spatial import ConvexHull
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Sdf, Vt
from settings import PAD_M, THUMB_PAD_M, HOME_ARM, ARM_PD, PALM_XYZ_M, PALM_RPY_RAD, HAND_JOINTS

HERE = Path(__file__).resolve().parent
ROOT = "/FR5_Aero"
HAND = HERE / "source/tetheria/right_hand.xml"


def mat(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def tf(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot(axis, angle):
    return np.array(Gf.Matrix3d(Gf.Rotation(Gf.Vec3d(*axis), math.degrees(angle)))).T


def quat(R):
    # Gf matrices use row vectors; the kinematics below use column vectors.
    return Gf.Quatf(Gf.Matrix3d(*R.T.ravel().tolist()).ExtractRotation().GetQuat())


def xyz(el, key="xyz"):
    return np.fromstring(el.get(key), sep=" ")


def pose(origin):
    if origin is None:
        return np.eye(4)
    T = np.eye(4)
    T[:3, 3] = xyz(origin)
    for axis, angle in zip(np.eye(3), xyz(origin, "rpy")):
        T[:3, :3] = rot(axis, angle) @ T[:3, :3]
    return T


def stl(filename):
    # Read the unscaled binary CAD surfaces without depending on a ROS installation.
    data = (HERE / filename).read_bytes()
    n = int.from_bytes(data[80:84], "little")
    assert len(data) == 84 + 50 * n
    records = np.frombuffer(data, dtype=[("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")], offset=84)
    points, ids = np.unique(records["v"].reshape(-1, 3), axis=0, return_inverse=True)
    assert np.isfinite(points).all()
    return points, ids.flatten().astype(np.int32)


def body(stage, name, T, mass, com, inertia, axes):
    obj = UsdGeom.Xform.Define(stage, ROOT + "/" + name)
    obj.AddTranslateOp().Set(Gf.Vec3d(*T[:3, 3].tolist()))
    obj.AddOrientOp().Set(quat(T[:3, :3]))
    UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
    api = UsdPhysics.MassAPI.Apply(obj.GetPrim())
    assert mass > 0 and min(inertia) > 0 and max(inertia) * 2 <= sum(inertia) + 1e-11
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia.tolist()))
    api.CreatePrincipalAxesAttr(quat(axes))


def surface(stage, path, filename, color, transform=None):
    if transform is None:
        transform = np.eye(4)
    if isinstance(filename, tuple):
        radii, center = filename
        # A uniformly sampled ellipsoid with poles exactly on the Y axis.
        n = 220
        i = np.arange(n)
        y = 1.0 - 2.0 * i / (n - 1)
        th = np.pi * (3.0 - np.sqrt(5.0)) * i
        x, z = np.sqrt(1.0 - y * y) * np.array([np.cos(th), np.sin(th)])
        unit = np.column_stack([x, y, z])
        verts = unit * radii + center
        faces = ConvexHull(verts).simplices.copy()
        a, b, c = verts[faces].transpose(1, 0, 2)
        wrong = np.sum(np.cross(b - a, c - a) * (a - center), axis=1) < 0.0
        faces[wrong] = faces[wrong, ::-1]
        faces = faces.ravel().astype(np.int32)
    else:
        verts, faces = stl(filename)
    verts = (verts @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    mesh = UsdGeom.Mesh.Define(stage, ROOT + "/" + path)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces) // 3, 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces))
    mesh.CreateExtentAttr([Gf.Vec3f(*v.tolist()) for v in (verts.min(0), verts.max(0))])
    mesh.CreateDisplayColorPrimvar("constant").Set([color])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("PhysxCollisionAPI")
    for k, dist in [("contactOffset", 0.0004), ("restOffset", 0.0)]:
        prim.CreateAttribute("physxCollision:" + k, Sdf.ValueTypeNames.Float, custom=False).Set(dist)


def joint(
    stage,
    name,
    parent,
    child,
    T,
    axis=None,
    limits=None,
    damping=0.0,
    stiffness=0.0,
    armature=0.0,
    velocity=None,
    effort=None,
):
    path = ROOT + "/joints/" + name
    q = HOME_ARM.get(name, 0.0)
    local = T.copy()
    if axis is None:
        obj = UsdPhysics.FixedJoint.Define(stage, path)
    else:
        obj = UsdPhysics.RevoluteJoint.Define(stage, path)
        assert np.array_equal(axis, np.eye(3)[axis.argmax()])
        obj.CreateAxisAttr("XYZ"[axis.argmax()])
        obj.CreateLowerLimitAttr(math.degrees(limits[0]))
        obj.CreateUpperLimitAttr(math.degrees(limits[1]))
        local[:3, :3] = T[:3, :3] @ rot(axis, q)
        prim = obj.GetPrim()
        prim.AddAppliedSchema("PhysxJointAPI")
        if velocity is not None:
            prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(
                math.degrees(velocity)
            )
        if armature:
            prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, custom=False).Set(
                float(armature)
            )
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        if effort is not None:
            drive.CreateMaxForceAttr(effort)
        drive.CreateTargetPositionAttr(math.degrees(q))
        drive.CreateStiffnessAttr(math.radians(stiffness))
        drive.CreateDampingAttr(math.radians(damping))
    obj.CreateBody0Rel().SetTargets([ROOT + "/" + parent])
    obj.CreateBody1Rel().SetTargets([ROOT + "/" + child])
    obj.CreateLocalPos0Attr(Gf.Vec3f(*T[:3, 3].tolist()))
    obj.CreateLocalRot0Attr(quat(T[:3, :3]))
    obj.CreateLocalPos1Attr(Gf.Vec3f(0))
    obj.CreateLocalRot1Attr(Gf.Quatf(1))
    return local


def build():
    stage = Usd.Stage.CreateNew(str(HERE / "fr5_aero.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, ROOT).GetPrim())
    UsdGeom.Scope.Define(stage, ROOT + "/joints")
    base = UsdPhysics.FixedJoint.Define(stage, ROOT + "/root_joint")
    base.CreateBody1Rel().SetTargets([ROOT + "/base_link"])
    UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
    arm = ET.parse(HERE / "source/fairino_description/urdf/fairino5_v6.urdf")
    poses = {"base_link": np.eye(4)}
    for j in arm.findall("joint"):
        name = j.get("name")
        parent, child = (j.find(k).get("link") for k in ("parent", "child"))
        limit = j.find("limit")
        kp, kd = ARM_PD[name]
        poses[child] = poses[parent] @ joint(
            stage,
            name,
            parent,
            child,
            pose(j.find("origin")),
            xyz(j.find("axis")),
            [float(limit.get(k)) for k in ("lower", "upper")],
            kd,
            kp,
            velocity=float(limit.get("velocity")),
            effort=float(limit.get("effort")),
        )
    for link in arm.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        assert not xyz(inertial.find("origin"), "rpy").any()
        I = inertial.find("inertia")
        M = np.array([[float(I.get("i" + "".join(sorted([i, j])))) for j in "xyz"] for i in "xyz"])
        values, R = np.linalg.eigh(M)
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        body(
            stage,
            name,
            poses[name],
            float(inertial.find("mass").get("value")),
            xyz(inertial.find("origin")),
            values,
            R,
        )
        filename = link.find("visual/geometry/mesh").get("filename")
        assert link.find("collision/geometry/mesh").get("filename") == filename
        for tag in ("visual", "collision"):
            assert np.allclose(pose(link.find(tag + "/origin")), np.eye(4))
        color = (
            (0.04, 0.22, 0.65)
            if name in ("base_link", "shoulder_link", "wrist2_link")
            else (0.69, 0.75, 0.8)
        )
        surface(stage, name + "/surface", filename.replace("package://", "source/"), color)

    model = mj.MjModel.from_xml_path(str(HAND))
    root = ET.parse(HAND)
    meshes = {m.get("name"): m.get("file") for m in root.findall("asset/mesh")}
    count = 0
    for element in root.find("worldbody/body/body").iter("body"):
        name = element.get("name")
        b = model.body(name)
        if name == "palm":
            T = tf(PALM_XYZ_M, Rotation.from_euler("xyz", PALM_RPY_RAD).as_matrix())
            poses[name] = poses["wrist3_link"] @ joint(stage, "wrist_to_palm", "wrist3_link", name, T)
        else:
            parent = model.body(int(b.parentid[0])).name
            T = tf(b.pos, mat(b.quat))
            if b.jntnum[0]:
                j = model.joint(int(b.jntadr[0]))
                assert j.name in HAND_JOINTS and np.allclose(j.pos, 0)
                d = int(j.dofadr[0])
                poses[name] = poses[parent] @ joint(
                    stage,
                    j.name,
                    parent,
                    name,
                    T,
                    j.axis,
                    j.range,
                    damping=model.dof_damping[d],
                    armature=model.dof_armature[d],
                )
            else:
                poses[name] = poses[parent] @ joint(stage, name + "_fixed", parent, name, T)
        body(stage, name, poses[name], b.mass[0], b.ipos, b.inertia, mat(b.iquat))
        for g in element.findall("geom[@mesh]"):
            key = g.get("mesh")
            p = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
            r = mat(np.fromstring(g.get("quat", "1 0 0 0"), sep=" "))
            pad = key.endswith("_tip_link")
            count += int(pad)
            surface(
                stage,
                name + ("/pad" if pad else "/surface"),
                HAND.parent / "assets" / meshes[key],
                (0.20, 0.22, 0.26) if pad else (0.048, 0.075, 0.12),
                tf(p, r),
            )
            if pad:
                shell = THUMB_PAD_M if "thumb" in name else PAD_M
                surface(stage, name + "/sensor", shell, (1.0, 0.24, 0.015))
    assert count == 5 and len(poses) == 28
    stage.GetRootLayer().Save()
    print(len(poses), "bodies, five pad collision meshes, palm at", poses["palm"][:3, 3])


if __name__ == "__main__":
    build()
