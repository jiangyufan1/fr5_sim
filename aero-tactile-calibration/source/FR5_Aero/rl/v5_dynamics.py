"""Offline C1 mass properties and C2/D2 force schedules for the V5 upright task.

All output is in SI units. No simulator, random sampling or mutable event clock.
Call mass_properties(...).physx() on each reset, including uniform controls.
Apply its three arrays to the selected single-body root_physx_view via
set_masses, set_coms, set_inertias (CPU float32, same indices). Read back
mass, COM translation and inertia afterwards. PhysX may rediagonalize and
choose an equivalent principal-axis quaternion. Keep the shape pose fixed.
"""
from dataclasses import dataclass
from math import isfinite, pi
from operator import index

import numpy as np

if __package__:
    from .task import HZ
    from .upright_shapes import _section, inertia
else:
    from task import HZ
    from upright_shapes import _section, inertia


@dataclass(frozen=True)
class MassProperties:
    mass_kg: float
    com_m: tuple[float, float, float]
    diagonal_kg_m2: tuple[float, float, float]
    sphere_z_m: float
    sphere_radius_m: float
    sphere_excess_kg: float
    sphere_mass_kg: float
    clearance_m: float

    def physx(self):
        """Raw RigidBodyView rows: kg, local xyz + xyzw, column-major COM tensor."""
        return (np.array([[self.mass_kg]], dtype=np.float32),
                np.array([[*self.com_m, 0., 0., 0., 1.]], dtype=np.float32),
                np.diag(self.diagonal_kg_m2).ravel(order='F').astype(np.float32)[None, :])


def mass_properties(kind, mass_g, com_z_mm=0., *, size_m=None,
                    ballast_fraction=.30, radius_mm=8.):
    """Symmetric prism containing a bonded denser spherical insert.

    size_m is (height X, width Z, depth Y) from upright.SIZES. Total mass
    includes the insert. ballast_fraction is the fraction of total mass in
    EXCESS of the displaced homogeneous matrix. This is equivalent to replacing
    a spherical cavity with an insert of mass sphere_mass_kg. With the defaults,
    a requested ±2..6 mm COM shift puts the sphere center at ±6.67..20 mm.

    com_z_mm=0 centers the same insert. For a homogeneous A1 control use
    ballast_fraction=0 and com_z_mm=0. No change to the outer collision mesh.
    """
    if size_m is None:
        from upright import SIZES
        if kind not in SIZES:
            raise ValueError(f'Unknown upright shape {kind!r}')
        size_m = SIZES[kind]
    height, width, depth = map(float, size_m)
    mass, z = float(mass_g) / 1000., float(com_z_mm) / 1000.
    fraction, radius = float(ballast_fraction), float(radius_mm) / 1000.
    if not all(isfinite(x) and x > 0 for x in (height, width, depth, mass, radius)):
        raise ValueError('Expected finite positive dimensions, mass and radius')
    if not isfinite(z) or not 0 <= fraction < 1 or (not fraction and z):
        raise ValueError('Invalid COM displacement or excess mass fraction')

    # The center lies on local Z. Test a ball against both end caps and every
    # inward-facing polygon plane, including the 96 flats of the round mesh.
    center = z / fraction if fraction else 0.
    radius = radius if fraction else 0.
    a = _section(kind) * [depth, width]
    b = np.roll(a, -1, axis=0)
    edge = b - a
    inward = np.column_stack((-edge[:, 1], edge[:, 0]))
    distances = (([0., center] - a) * inward).sum(axis=1) / np.linalg.norm(edge, axis=1)
    clearance = min(height / 2, float(distances.min())) - radius
    if clearance <= 0:
        raise ValueError('Ballast sphere must be strictly inside the polygonal solid')

    # Treat the insert as matrix plus a spherical excess. Both component
    # centers lie on Z, so the parallel-axis terms affect only Ixx and Iyy.
    volume = height * np.sum(a[:, 0]*b[:, 1] - b[:, 0]*a[:, 1]) / 2
    excess = mass * fraction
    base = mass - excess
    sphere = excess + base * (4*pi*radius**3/3) / volume
    diagonal = inertia(kind, height, width, depth, base) + .4*excess*radius**2
    diagonal[:2] += base*z**2 + excess*(center-z)**2
    if not (np.isfinite(diagonal).all() and (diagonal > 0).all() and 0 <= sphere < mass):
        raise ValueError('Invalid mass properties')
    return MassProperties(mass, (0., 0., z), tuple(map(float, diagonal)), center,
                          radius, excess, float(sphere), clearance)


TRIGGER_S = 2.55
ZERO = (0., 0., 0.)


def _tick(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('Expected a nonnegative integer physics tick')
    return index(value)


@dataclass(frozen=True)
class EventTrace:
    """Scheduled [start_k, stop_k) and observed samples, including truncated runs."""
    trigger_k: int | None
    start_k: int | None
    stop_k: int | None
    force_N: np.ndarray
    applied_ticks: int
    after_ticks: int

    @property
    def withdrawn(self):
        """True only if at least one post-removal sample was observed."""
        return self.after_ticks > 0


@dataclass(frozen=True)
class ForceEvent:
    """One force at the COM in world coordinates, evaluated BEFORE each tick.

    k=0 is the first policy-window physics sample (absolute self.k - START).
    Use phase_s = self.phase / HZ before the phase increments. Latch trigger_k
    from the first sample with phase_s >= 2.55. Reset it to None each episode.
    Durations and delays are physical ticks at 480 Hz regardless of path speed.
    C2: signed world Y force. D2: positive magnitude directed down world -Z.
    """
    stage: str
    force_N: float
    delay_ticks: int
    duration_ticks: int

    def __post_init__(self):
        if self.stage not in ('C2', 'D2') or not isfinite(self.force_N) or self.force_N == 0:
            raise ValueError('Expected C2 or D2 and a finite nonzero force')
        if self.stage == 'D2' and self.force_N < 0:
            raise ValueError('D2 expects a positive downward load magnitude')
        _tick(self.delay_ticks)
        if not _tick(self.duration_ticks):
            raise ValueError('Expected a positive duration in ticks')

    @property
    def world_N(self):
        f = float(self.force_N)
        return (0., f, 0.) if self.stage == 'C2' else (0., 0., -f)

    def window(self, trigger_k):
        start = _tick(trigger_k) + index(self.delay_ticks)
        return start, start + index(self.duration_ticks)

    def at(self, k, phase_s, trigger_k=None):
        """Return (updated trigger_k, world force xyz in N). Carry trigger_k forward."""
        k = _tick(k)
        if not isfinite(phase_s) or phase_s < 0:
            raise ValueError('Invalid path phase in seconds')
        if trigger_k is None:
            if phase_s < TRIGGER_S:
                return None, ZERO
            trigger_k = k
        if _tick(trigger_k) > k:
            raise ValueError('Trigger cannot be in the future')
        start, stop = self.window(trigger_k)
        return trigger_k, self.world_N if start <= k < stop else ZERO

    def trace(self, phase_s):
        """Reconstruct the schedule from a 480 Hz pre-tick phase series in seconds.

        after_ticks counts recorded time, irrespective of grasp or placement.
        Separately verify continuous stable carrying after removal for >=240 ticks.
        """
        phase = np.asarray(phase_s, dtype=float)
        if phase.ndim != 1 or not np.isfinite(phase).all() or (phase < 0).any() or (np.diff(phase) < 0).any():
            raise ValueError('Expected a finite nondecreasing vector of pre-tick phase seconds')
        force = np.zeros((len(phase), 3))
        crossings = np.flatnonzero(phase >= TRIGGER_S)
        if not len(crossings):
            return EventTrace(None, None, None, force, 0, 0)
        trigger = int(crossings[0])
        start, stop = self.window(trigger)
        force[start:stop] = self.world_N
        return EventTrace(trigger, start, stop, force,
                          max(0, min(stop, len(phase)) - start), max(0, len(phase) - stop))
