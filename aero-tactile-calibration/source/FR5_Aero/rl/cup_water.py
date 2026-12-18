"""CPU water proxy for the 120 mm paper cup, fixed 480 Hz, SI / mL.

The C++ kernel approximates density with four unilateral PBF iterations. Free jets
and escaped drops are ballistic and do not collide with one another, the hand,
or other objects. The table records first impacts at z=0, without puddle flow.
No surface tension, calibrated viscosity, air, or deformation. Volume resolution
is 0.25 mL. This is a coarse load/flow model, not validated CFD.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    src = Path(__file__).with_suffix(".cpp").resolve()
    folder = Path(os.environ.get("TMPDIR", str(src.parent / ".build")))
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / ("water_" + hashlib.sha256(src.read_bytes()).hexdigest()[:20] + ".so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            output = Path(tmp) / "water.so"
            subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(output)],
                           check=True, env={**os.environ, "TMPDIR": str(folder.resolve())})
            output.replace(target)
    step = ct.CDLL(str(target.resolve())).water_step
    step.argtypes = [ct.c_int] + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 6
    step.restype = ct.c_int
    return step


class Water:
    """Call step once before every physics tick. Points become available on first step.

    'dynamic' returns filtered cup wall reaction from the particle solver. Its
    40 ms smoothing and force/torque limits trade transient accuracy for stability.
    'quasistatic' instead returns current contained weight at its centroid, ignoring
    accelerations and jet impacts. In either case do not add water mass separately.
    """
    particle_ml = 0.25
    dt = 1. / 480.

    def __init__(self, initial_ml=0., seed=0, coupling="dynamic"):
        if coupling not in ("dynamic", "quasistatic"):
            raise ValueError("coupling must be dynamic or quasistatic")
        self.coupling = coupling
        n = int(round(initial_ml / self.particle_ml))
        if n < 0 or n > 480 or abs(n*self.particle_ml - initial_ml) > 1e-8:
            raise ValueError("Initial water must be 0..120 mL in increments of 0.25 mL")
        self._step = _kernel()
        self._rng = np.random.default_rng(seed)
        self.initial_ml = n * self.particle_ml
        self._n = n
        self._state = np.zeros((max(n, 512), 7))
        self._state[:n, 6] = 1.
        self._carry = 0.
        self._prev = None
        self._load = np.zeros(6)
        self._raw = np.zeros(6)

    @property
    def points(self):
        """World xyz in emission order. Copy if storing frames."""
        return self._state[:self._n, :3]

    @property
    def inside(self):
        return self._state[:self._n, 6] == 1

    @property
    def escaped(self):
        flags = self._state[:self._n, 6]
        return (flags == 2) | (flags == 4)

    @property
    def landed(self):
        return self._state[:self._n, 6] >= 3

    @property
    def inside_ml(self):
        return np.count_nonzero(self.inside) * self.particle_ml

    @property
    def added_ml(self):
        return self._n * self.particle_ml - self.initial_ml

    @property
    def out_ml(self):
        """Current outside volume, including the jet before it reaches the cup."""
        return self._n * self.particle_ml - self.inside_ml

    def _fill(self, c, r):
        if not self._n:
            return
        a, b = np.mgrid[-5:6, -5:6].reshape(2, -1)
        yz = .0066 * np.column_stack((a + b*.5, b*np.sqrt(.75)))
        yz = yz[np.linalg.norm(yz, axis=1) < .0291]
        for start in range(0, self._n, len(yz)):
            count = min(len(yz), self._n - start)
            phi = self._rng.uniform(0., 2*np.pi)
            u, v = np.cos(phi), np.sin(phi)
            y = self._rng.permutation(yz)[:count] @ np.array([[u, -v], [v, u]])
            x = .0549 - .0066 * (start // len(yz))
            self.points[start:start+count] = np.column_stack((np.full(count, x), y)) @ r.T + c

    def _inject(self, nozzle, rate):
        if not np.isfinite(rate) or not 0 <= rate <= 120.:
            raise ValueError("rate_ml_s must be 0..120")
        if rate == 0.:
            return
        src = np.asarray(nozzle, dtype=float)
        if src.shape != (3,) or not np.isfinite(src).all():
            raise ValueError("A finite world xyz nozzle is required for inflow")
        self._carry += rate * self.dt / self.particle_ml
        if self._carry < 1. - 1.e-10:
            return
        self._carry -= 1.
        if self._n == len(self._state):
            self._state = np.vstack([self._state, np.zeros_like(self._state)])
        # 8 mm orifice, downward atmospheric jet. Sub-particle offset breaks symmetry.
        self._state[self._n, :3] = src
        self._state[self._n, :2] += self._rng.uniform(-.0015, .0015, 2)
        self._state[self._n, 5] = -rate * 1.e-6 / (np.pi * .004**2)
        self._n += 1

    def _weight(self, center):
        rel = self.points[self.inside] - center
        x, y = rel[:, :2].sum(axis=0)
        self._load[:] = 0., 0., -len(rel), -y, x, 0.
        self._load *= 9.81 * self.particle_ml * .001

    def step(self, center, rotation, nozzle=None, rate_ml_s=0.):
        """Return world force [N], torque [N m] about the cup centre. Local +X points down."""
        c = np.array(center, dtype=np.float64, order="C")
        r = np.array(rotation, dtype=np.float64, order="C")
        if c.shape != (3,) or r.shape != (3, 3) or not (np.isfinite(c).all() and np.isfinite(r).all()):
            raise ValueError("Expected finite center (3,) and rotation (3,3)")
        if self._prev is None:
            self._fill(c, r)
            self._weight(c)
            self._prev = (c, r)
        self._inject(nozzle, rate_ml_s)
        if self._step(self._n, self._state, c, r, *self._prev, self._raw):
            raise FloatingPointError("Water solver failure")
        self._prev = c, r
        if self.coupling == "quasistatic":
            self._weight(c)
        else:
            # Low-pass the reaction, then bound the load under impulsive cup motion.
            self._load += (1 - np.exp(-self.dt/.040)) * (self._raw - self._load)
            for part, cap in ((self._load[:3], 1.35), (self._load[3:], .065)):
                norm = np.linalg.norm(part)
                if norm > cap:
                    part *= cap/norm
        if not np.isfinite(self._load).all():
            raise FloatingPointError("Nonfinite water reaction")
        return self._load[:3].copy(), self._load[3:].copy()
