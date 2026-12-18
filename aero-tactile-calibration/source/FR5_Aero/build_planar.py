"""Build an independent five-pad planar FR5/Aero asset with standalone usd-core.

Distances in the USD are metres in the distal frame. The initial sensor mesh
is a single cuboid. The tactile reader partitions it into 10 x 6 at install.
The original curved USD is read only. This script requires no Isaac runtime.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from settings import FINGERS, PAD_M, THUMB_PAD_M

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "fr5_aero.usd"
ASSET = ROOT / "fr5_aero_planar.usd"
REPORT = ROOT / "planar_geometry.json"
# Four vertices on the -Y (front) face followed by their +Y partners.
QUADS = np.array([[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
                  [3, 2, 6, 7], [0, 3, 7, 4], [1, 5, 6, 2]], dtype=np.int32)
FACES = QUADS[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
CHANGED = ("points", "faceVertexCounts", "faceVertexIndices", "extent")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh(stage, finger, name):
    path = f"/FR5_Aero/right_{finger}_distal_link/{name}"
    m = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if not m or m.GetLocalTransformation() != Gf.Matrix4d(1):
        raise ValueError(f"Unexpected mesh or local transform at {path}")
    if not m.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"Missing collision mesh at {path}")
    return m


def points(finger):
    radii, center = THUMB_PAD_M if finger == "thumb" else PAD_M
    x, y, z = radii
    delta = np.array([(a, b, c) for b in (-y, 0)
                     for a, c in ((-x, -z), (x, -z), (x, z), (-x, z))],
                    dtype=float)
    return (delta + center).astype(np.float32)


def clone(stage):
    layer = Sdf.Layer.CreateAnonymous("planar.usda")
    layer.TransferContent(stage.GetRootLayer())
    return Usd.Stage.Open(layer)


def build(original):
    stage = clone(original)
    for finger in FINGERS:
        m = mesh(stage, finger, "sensor")
        v = points(finger)
        m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
        m.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(FACES), 3))
        m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(FACES.ravel()))
        m.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(m.GetPointsAttr().Get()))
    if not stage.GetRootLayer().Export(str(ASSET)):
        raise RuntimeError(f"Failed to export {ASSET}")


def check(original, stage, finger):
    m = mesh(stage, finger, "sensor")
    v = np.asarray(m.GetPointsAttr().Get(), float)
    lo, hi = v.min(0), v.max(0)
    np.testing.assert_array_equal(v, points(finger))
    np.testing.assert_array_equal(np.array(m.GetExtentAttr().Get()), [lo, hi])
    np.testing.assert_array_equal(np.array(m.GetFaceVertexCountsAttr().Get()), np.full(12, 3))
    tri = np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    np.testing.assert_array_equal(tri, FACES)
    a, b, c = v[tri].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    if not np.all(np.sum(n * (a - v.mean(0)), axis=1) > 0):
        raise ValueError(f"{finger}: inward triangle")
    np.testing.assert_allclose(n[:2]/np.linalg.norm(n[:2], axis=1, keepdims=True),
                               [[0, -1, 0]]*2, atol=1.e-12)
    original_y = np.asarray(mesh(original, finger, "sensor").GetPointsAttr().Get())[:, 1].min()
    np.testing.assert_allclose(lo[1], original_y, atol=3.e-9, rtol=0.)
    # The minimum projection of a convex hull is the minimum of its vertices.
    # This conservative bound covers all x,z, even outside the pad footprint.
    front = {key: float(np.asarray(mesh(stage, finger, key).GetPointsAttr().Get())[:, 1].min())
             for key in ("surface", "pad")}
    clearance = min(front.values()) - lo[1]
    if clearance <= 0:
        raise ValueError(f"{finger}: original collider may occlude measuring face")
    width, depth, height = (hi - lo) * 1000
    return dict(front_y_mm=lo[1]*1000, back_y_mm=hi[1]*1000, center_z_mm=(lo[2]+hi[2])*500,
                width_mm=width, length_mm=height, thickness_mm=depth,
                pitch_xz_mm=[width/6, height/10], face_area_mm2=width*height,
                original_sensor_front_y_mm=1000*float(original_y),
                other_front_y_mm={key: y*1000 for key, y in front.items()},
                guaranteed_lead_mm=clearance*1000)


def main():
    before = sha(SOURCE)
    original = Usd.Stage.Open(str(SOURCE))
    if UsdGeom.GetStageMetersPerUnit(original) != 1.:
        raise ValueError("Expected a metric source stage")
    build(original)
    result = Usd.Stage.Open(str(ASSET))
    checks = {digit: check(original, result, digit) for digit in FINGERS}
    # Restore the original four attributes on a private scratch layer. Every
    # other authored property must be identical, including masses and joints.
    restored = clone(result)
    for finger in FINGERS:
        a = mesh(original, finger, "sensor").GetPrim()
        b = mesh(restored, finger, "sensor").GetPrim()
        for key in CHANGED:
            b.GetAttribute(key).Set(a.GetAttribute(key).Get())
    if (sha(SOURCE) != before or
            restored.GetRootLayer().ExportToString() != original.GetRootLayer().ExportToString()):
        raise ValueError("Unexpected changes outside the five sensor meshes")
    report = dict(source=SOURCE.name, source_sha256=before, asset=ASSET.name, asset_sha256=sha(ASSET),
                  changed_per_sensor=list(CHANGED), all_other_properties_unchanged=True,
                  frame="distal link", outward_normal=[0, -1, 0], rows_z=10, cols_x=6,
                  bound="Static projection along local -Y against the same link's pad and surface only. "
                        "No inference about side, oblique, or moving contact.",
                  fingers=checks)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(ASSET, report["asset_sha256"])
    for digit, data in checks.items():
        print(f'{digit}: front lead >= {data["guaranteed_lead_mm"]:.6f} mm')


if __name__ == "__main__":
    main()
