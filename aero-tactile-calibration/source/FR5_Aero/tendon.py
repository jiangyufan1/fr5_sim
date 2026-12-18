"""One-hand transmission for Isaac Lab. No hand position servos or MuJoCo runtime."""

from pathlib import Path
import numpy as np
from settings import HAND_JOINTS, PAIRS

ROOT = np.array([0, 3, 6, 9, 13])
MID, END = np.array(PAIRS).T
LINE = np.array([0, 4, 8, 12, 16, 17])
CHANNELS = np.array([0, 1, 2, 3, 5, 6])
ROWS = np.arange(5)


class Transmission:
    """Each digit's tendon path is separable into a base and a distal section."""

    def __init__(self, path=Path(__file__).with_name("routing.npz")):
        with np.load(path) as f:
            self.__dict__.update({k: f[k] for k in f.files})
        assert list(self.joints) == list(HAND_JOINTS)
        self.n = self.base.shape[0] - 1

    def evaluate(self, q):
        # Per-finger, 4 lengths, then their derivatives w.r.t. three finger angles.
        u = np.clip(q / self.upper, 0, 1) * self.n
        i = np.minimum(u.astype(int), self.n - 1)
        a, b, c = i[ROOT], i[MID], i[END]
        x, y, z = ((u - i)[index, None, None] for index in (ROOT, MID, END))
        t = self.base[a, ROWS] * (1 - x) + self.base[a + 1, ROWS] * x
        v = self.distal
        t += (v[b, c, ROWS] * (1 - z) + v[b, c + 1, ROWS] * z) * (1 - y) + (
            v[b + 1, c, ROWS] * (1 - z) + v[b + 1, c + 1, ROWS] * z
        ) * y
        return t[:, :, 0].reshape(-1), t[:, :, 1:]

    def torque(self, q, dq, command):
        if np.shape(command) != (7,) or not np.isfinite(command).all():
            raise ValueError("Expected seven finite actuator commands")
        length, J = self.evaluate(q)
        target = np.clip(command, *self.limits.T)
        force = self.k * (self.rest - length)
        # Preserve the signed length servo from MJCF, including its idealized return force.
        force[LINE] = self.kp[CHANNELS] * (target[CHANNELS] - length[LINE])
        tau = np.zeros(16)
        tau[12] = self.kp[4] * (target[4] - q[12])
        tau[ROOT], tau[MID], tau[END] = np.einsum("fsj,fs->jf", J, force.reshape(5, 4))
        # Finite penalty approximation of the source five equality constraints.
        reaction = 40.0 * (q[MID] - q[END]) + 0.25 * (dq[MID] - dq[END])
        tau[MID] -= reaction
        tau[END] += reaction
        # The angular viscous damping and rotor armature are set on the USD joints.
        return tau - self.friction * np.tanh(dq / 0.04)
