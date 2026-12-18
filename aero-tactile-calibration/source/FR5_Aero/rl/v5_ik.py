"""Local world-frame FR5 palm corrections for the fixed-base simulation.

The target is relative to the nominal configuration at this tick. Interpolation
and joint-speed limits along the path are the caller's responsibility.
"""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from settings import PALM_XYZ_M, PALM_RPY_RAD


def _chain():
    # Same fixed world base and joint order as build.py. Load the geometry once.
    urdf = ET.parse(_ROOT / "source/fairino_description/urdf/fairino5_v6.urdf")
    joints = [urdf.find(f"joint[@name='j{i}']") for i in range(1, 7)]
    rest = np.tile(np.eye(4), (6, 1, 1))
    limits = np.empty((6, 2))
    for i, joint in enumerate(joints):
        if joint.get("type") != "revolute" or joint.find("axis").get("xyz").split() != ["0", "0", "1"]:
            raise ValueError("Unexpected FR5 joint convention")
        origin = joint.find("origin")
        rest[i, :3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        rest[i, :3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        limits[i] = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
    return rest, limits.T


_REST, (_LOW, _HIGH) = _chain()
_MOUNT = np.asarray(PALM_XYZ_M)
_ROT = Rotation.from_euler("xyz", PALM_RPY_RAD).as_matrix()
_DAMPING = np.eye(6) * 1.e-6


def _forward(q):
    """Return world palm pose and world joint frames, including each local Z turn."""
    c, s = np.cos(q)[:, None], np.sin(q)[:, None]
    x, y = _REST[:, :3, 0], _REST[:, :3, 1]
    frames = _REST.copy()
    frames[:, :3, 0] = x*c + y*s
    frames[:, :3, 1] = y*c - x*s
    for i in range(1, 6):
        frames[i] = frames[i-1] @ frames[i]
    wrist = frames[-1]
    return wrist[:3, 3] + wrist[:3, :3] @ _MOUNT, wrist[:3, :3] @ _ROT, frames


def correct(q6, delta6):
    """Return six float32 joint targets in radians for a local palm correction.

    delta6[:3] is translation in world metres. delta6[3:] is a world rotation
    vector in radians about the palm origin, not about the base. Designed for
    6 mm and 5 degree per-axis excursions near the upright nominal path.
    """
    q = np.asarray(q6, dtype=np.float64)
    d = np.asarray(delta6, dtype=np.float64)
    if q.shape != (6,) or d.shape != (6,) or not (np.isfinite(q).all() and np.isfinite(d).all()):
        raise ValueError("Expected finite q6 and delta6 vectors")
    if not d.any():
        return q.astype(np.float32)

    p, rot, frames = _forward(q)
    goal_p = p + d[:3]
    goal_r = Rotation.from_rotvec(d[3:]).as_matrix() @ rot
    error = d.copy()
    jt = np.empty((6, 6))
    for _ in range(5):
        # Each row of J.T is the velocity twist induced by a unit joint rate.
        axis = frames[:, :3, 2]
        jt[:, :3] = np.cross(axis, p - frames[:, :3, 3])
        jt[:, 3:] = axis
        dq = np.linalg.solve(jt @ jt.T + _DAMPING, jt @ error)
        q = np.clip(q + dq / max(1., np.abs(dq).max() / .20), _LOW, _HIGH)
        p, rot, frames = _forward(q)
        error[:3] = goal_p - p
        error[3:] = Rotation.from_matrix(goal_r @ rot.T).as_rotvec()
        if error @ error < 1.e-16:
            break
    if np.linalg.norm(error[:3]) > 1.e-6 or np.linalg.norm(error[3:]) > 1.e-5:
        raise ValueError("FR5 palm correction exceeds local IK reach")
    return q.astype(np.float32)
