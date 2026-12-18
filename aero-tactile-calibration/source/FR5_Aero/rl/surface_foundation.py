"""CPU integration for Foundation, backed by libsurface_foundation.so (bash build.sh).

One instance per active contact history. Poses, twists and COMs are world
coordinates in SI units. The caller retains the 3 mm envelope check.
"""
import ctypes as C
from pathlib import Path

import numpy as np
from foundation import Foundation
from foundation_world import _frame, _rotation

_integrate = C.CDLL(str(Path(__file__).with_name("libsurface_foundation.so"))).integrate_surface
_integrate.restype = C.c_double
_integrate.argtypes = [C.c_int] + [C.c_void_p]*12 + [C.c_double]*2 + [C.c_void_p]*2

_layer = Foundation(subdivisions=16)
_grid = np.ascontiguousarray(np.concatenate(
    [_layer.pitch, _layer.xy[:, 0, :, 0], _layer.xy[:, :, 0, 1]], axis=1))
del _layer
_empty = np.zeros((5, 5))


def _array(a, shape):
    a = np.ascontiguousarray(a, np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {shape} array")
    return a


class FastFoundation:
    """Use the outward surface normal. step returns signed sensor components.
    The returned depth is still along the pad ray for its 3 mm safety check.
    See max_normal_depth_m and interface_normal_N for surface-frame quantities."""

    def __init__(self, models, material):
        if not models:
            raise ValueError("At least one convex contact model is required")
        self._count = len(models)
        self._cuts = np.cumsum([0] + [len(m.offsets) for m in models], dtype=np.int32)
        self._normals = np.ascontiguousarray(np.concatenate([m.normals for m in models]), np.float64)
        self._offsets = np.ascontiguousarray(np.concatenate([m.offsets for m in models]), np.float64)
        if self._normals.shape != (len(self._offsets), 3) or self._offsets.ndim != 1:
            raise ValueError("Invalid plane array")
        self._corners = models[0].corners if self._count == 1 else None
        self._material = np.array([material.kn, material.kt, material.cn, material.ct,
                                   material.static, material.dynamic], dtype=np.float64)
        self._history = np.zeros((5, 160, 96, 7))
        self._tick = 0
        self._diagnostics(np.zeros(952))

    def reset(self):
        self._tick = 0
        self._history.fill(0.)
        self._diagnostics(np.zeros(952))

    def _diagnostics(self, out):
        self.interface_normal_N = out[936:941].copy()
        self.max_normal_depth_m = float(out[941])
        self.negative_z_N = out[942:947].copy()
        self.sliding_sites = int(out[947])
        self.union_extensions = int(out[948])
        self.normal_changes = int(out[949])
        self.active_sites = int(out[950])
        self.projected_pressure_N = float(out[951])

    def step(self, tip, obj, com, obj_com, dt):
        tip = _array(tip, (5, 13))
        obj = _array(obj, (13,))
        com = _array(com, (5, 3))
        obj_com = _array(obj_com, (3,))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Positive finite dt required")
        origins, bases = _frame(tip)
        rot = _rotation(obj)
        n = self._normals @ rot.T
        s = np.ascontiguousarray((origins - obj[:3]) @ n.T + self._offsets)
        abc = np.ascontiguousarray(bases @ n.T)
        bounds = _empty
        if self._corners is not None:
            aligned = (np.max(np.abs(abc), axis=2) > 1.-5.e-11).all(1)
            if aligned.any():
                world = self._corners @ rot.T + obj[:3]
                uvw = (world[None] - origins[:, None]) @ bases.transpose(0, 2, 1)
                lo, hi = uvw.min(axis=1), uvw.max(axis=1)
                center = (hi[:, :2] + lo[:, :2]) * .5
                half = (hi[:, :2] - lo[:, :2]) * .5
                bounds = np.empty((5, 5))
                bounds[:, :2], bounds[:, 2:4] = center - half, center + half
                bounds[:, 4] = aligned
                bounds[aligned & ((hi[:, 2] <= 0.) | (lo[:, 2] > 0.)), 4] = -1.
        out = np.empty(952)
        self._tick += 1
        depth = _integrate(
            self._count, self._cuts.ctypes.data, abc.ctypes.data, s.ctypes.data,
            bounds.ctypes.data, _grid.ctypes.data, origins.ctypes.data, bases.ctypes.data,
            tip.ctypes.data, obj.ctypes.data, com.ctypes.data, obj_com.ctypes.data,
            self._material.ctypes.data, dt, self._tick, self._history.ctypes.data, out.ctypes.data)
        self._diagnostics(out)
        return (out[:900].reshape(5, 10, 6, 3), depth, out[900:915].reshape(5, 3),
                out[915:930].reshape(5, 3), out[930:933], out[933:936])
