"""Task, observation and scoring definitions. Independent of Kit and the simulator."""

from dataclasses import dataclass
import math
import numpy as np

HZ = 480
DT = 1.0 / HZ
REPEAT = 12  # 40 Hz policy
START = 864  # start of the action window in the original trial
PREP = START - 48
FREE = 1344  # support ends at this physics tick
LIFT = FREE + 120
END = 2304
HORIZON = (END - START) // REPEAT
FLOOR_N = 0.01
V2 = "grip_v2"
LEGACY = "legacy_v1"
SHEAR_TAU_S = 0.050
SHEAR_DEAD_N_S = 0.25
SHEAR_SCALE_N_S = 1.0
FORCE_SCALE_N = 2.0
TERMINAL_SCORE = 30.0
PAD_STATIC, PAD_DYNAMIC = 0.90, 0.80
DEFAULT_ROWS = 10  # along the distal link's Z axis
DEFAULT_COLS = 6  # across X


def validate_grid(rows, cols):
    for n in (rows, cols):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 16:
            raise ValueError("rows and cols must be integers in [1, 16]")


def contact_offsets_m(rows, cols):
    """PhysX contact margins of the pad and payload, respectively, in metres."""
    validate_grid(rows, cols)
    # Retain the coarse-grid baseline. On the 10x6 pad the original 0.4 mm
    # envelope lets a centered probe generate contacts on adjacent convexes.
    if max(rows, cols) <= 4:
        return 0.0004, 0.0004
    return 0.00005, 0.00004


# Six tendon displacements in metres. Element 4 is thumb abduction in radians.
SCALE = np.array([0.00075, 0.00075, 0.00075, 0.00075, 0.020, 0.00055, 0.00060])
# Positive flexion residuals shorten the corresponding tendons.
DIRECTION = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0])


@dataclass(frozen=True)
class TaskConfig:
    rows: int = DEFAULT_ROWS
    cols: int = DEFAULT_COLS
    mode: str = "array"
    mass_g: tuple = (15.0, 15.0)
    friction: tuple = (1.0, 1.0)  # payload dynamic friction
    jitter_mm: float = 0.0
    pulse_n: float = 0.0
    effort_weight: float = 0.15
    shear_weight: float = 0.12
    reward_version: str = V2
    residual_scale: float = 0.15
    scene: str = "upright"
    objects: tuple = ("box", "hex", "round")

    static_friction: tuple | None = None  # paired with dynamic; defaults to dynamic + 0.1
    pad_combine: str = "average"
    pulse_min_n: float | None = None  # absent means fixed magnitude

    sensor_geometry: str | None = None

    def __post_init__(self):
        if self.sensor_geometry is None:
            default = "foundation" if (self.rows,self.cols)==(10,6) else "planar"
            object.__setattr__(self, "sensor_geometry", default)
        if self.sensor_geometry == "foundation" and (self.rows,self.cols)!=(10,6):
            raise ValueError("Foundation requires 10 rows and 6 columns")
        if self.sensor_geometry not in ("planar", "curved", "foundation"):
            raise ValueError("Unknown sensor geometry")
        if self.mode not in ("array", "net", "none"):
            raise ValueError("mode must be array, net or none")
        validate_grid(self.rows, self.cols)
        if self.scene not in ("upright", "fixture"):
            raise ValueError("Unknown scene")
        if self.scene == "upright" and (
            not self.objects
            or len(set(self.objects)) != len(self.objects)
            or set(self.objects) - {"box", "hex", "oct", "round", "round_s", "round_l", "cup"}
            or self.reward_version != V2
        ):
            raise ValueError("Expected distinct upright workpieces with grip_v2")
        if self.reward_version not in (V2, LEGACY):
            raise ValueError("Unknown reward version")
        if not 0 < self.residual_scale <= 1:
            raise ValueError("Residual scale must be in (0, 1]")
        for name in ("mass_g", "friction"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi < math.inf:
                raise ValueError(f"invalid {name}")
        for val in (self.jitter_mm, self.pulse_n, self.effort_weight, self.shear_weight):
            if not 0 <= val < math.inf:
                raise ValueError("invalid task parameter")

        if self.pad_combine not in ("average", "min"):
            raise ValueError("invalid pad combine mode")
        if self.pulse_min_n is not None and not 0 <= self.pulse_min_n <= self.pulse_n:
            raise ValueError("invalid pulse interval")
        if self.static_friction is not None:
            lo, hi = self.static_friction
            if not (self.friction[0] <= lo <= hi < math.inf and self.friction[1] <= hi):
                raise ValueError("static coefficients must be at least the paired dynamic values")

    def sample_friction(self, rng):
        if self.static_friction is None:
            dynamic = float(rng.uniform(*self.friction))
            return dynamic + 0.1, dynamic
        u = float(rng.random())
        return tuple(lo + u * (hi - lo) for lo, hi in (self.static_friction, self.friction))

    def pad_pair(self, static, dynamic):
        if self.pad_combine == "min":
            return min(PAD_STATIC, static), min(PAD_DYNAMIC, dynamic)
        return (PAD_STATIC + static) / 2, (PAD_DYNAMIC + dynamic) / 2

    def sample_pulse(self, rng):
        if self.pulse_min_n is None:
            return self.pulse_n
        return float(rng.uniform(self.pulse_min_n, self.pulse_n))

    @property
    def obs_dim(self):
        features = {"array": self.rows * self.cols * 15, "net": 15, "none": 0}
        return 2 * features[self.mode] + 7


def smooth(t):
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, t)))


def reference(ready, goal, k):
    t = k * DT - 0.8
    u = ready + smooth(t / 1.45) * (goal - ready)
    u[5:] = ready[5:] + smooth(t - 0.52) * (goal[5:] - ready[5:])
    return u


def arm_trajectory(home):
    a, b = 0.425, 0.39501
    v, w = home["j2"], home["j3"]
    x = a * math.cos(v) + b * math.cos(v + w)
    z = a * math.sin(v) + b * math.sin(v + w)

    def angles(k):
        h = z - 0.04 * smooth((k - LIFT) * DT)
        r = math.acos((x * x + h * h - a * a - b * b) / (2 * a * b))
        q = math.atan2(h, x) - math.atan2(b * math.sin(r), a + b * math.cos(r))
        return [q, r, -math.pi / 2 - q - r]

    return np.asarray([angles(k) for k in range(END)], dtype=np.float32)


def net_force(force, axes):
    # Rows of axes are the three cell directions expressed in the distal frame.
    return np.einsum("frcij,frci->fj", axes, force)


def observed(cfg, axes, current, previous, residual):
    data = []
    for f in (current, previous):
        if cfg.mode == "net":
            data.append(net_force(f, axes).ravel())
        elif cfg.mode == "array":
            data.append(f.ravel())
    # Fixed, sign-preserving scale. No hidden object/phase labels or online normalizer.
    values = [np.arcsinh(x / 0.1) for x in data] + [residual]
    obs = np.concatenate(values).astype(np.float32)
    if obs.shape != (cfg.obs_dim,) or not np.isfinite(obs).all():
        raise FloatingPointError("invalid tactile observation")
    return obs


def legacy_score_interval(cfg, free, loaded_fraction, all_loaded, normal_sum, shear_rate, drift_mm, delta):
    # Only reward force economy after removing support, with all five fingers loaded.
    movement = 0.012 * float(np.mean(delta * delta))
    if not free:
        return 0.04 * loaded_fraction - movement
    if not all_loaded:
        return -0.30 - 0.20 * (1 - loaded_fraction) - movement
    force_cost = cfg.effort_weight * min(2.0, normal_sum / 4.0)
    shear_cost = cfg.shear_weight * min(2.0, shear_rate / 10.0)
    return 0.80 - 0.30 * min(1.0, drift_mm / 5.0) - force_cost - shear_cost - movement


def completed(free_count, loaded_count, rise_mm, max_drift_mm, bad_contact):
    return bool(
        not bad_contact
        and free_count == END - FREE
        and loaded_count == free_count
        and rise_mm > 35.0
        and max_drift_mm < 5.0
    )


def shear_update(force, axes, last_magnitude, last_derivative, dt):
    """Sum tangential vectors in each distal frame, then filter the derivative of their norms."""
    summed = np.einsum("frci,frcij->fj", force[..., :2], axes[..., :2, :])
    magnitude = np.linalg.norm(summed, axis=1)
    keep = math.exp(-dt / SHEAR_TAU_S)
    derivative = keep * last_derivative + (1 - keep) * (magnitude - last_magnitude) / dt
    return magnitude, derivative


def stop_reason(version, free, all_loaded, bad, peak_load, rise_mm, drift_mm):
    if bad:
        return "outside_pad"
    if peak_load > 8.0:
        return "force_limit"
    if free:
        if rise_mm < -12.0 or drift_mm > 18.0:
            return "drop"
        # Both conditions permanently preclude a strict success.
        if version == V2:
            if not all_loaded:
                return "contact_loss"
            if drift_mm >= 5.0:
                return "pose_error"
    return ""


def reward_terms(cfg, free, loaded_fraction, all_loaded, peak_normal, shear_rate, delta, *, done, success):
    """Signed v2 reward terms. Only successful contact intervals earn low-force credit."""
    failure = (done and not success) or (free and not all_loaded)
    excess = max(0.0, shear_rate - SHEAR_DEAD_N_S)
    holding = free and not failure
    return dict(
        approach=0.02 * loaded_fraction if not free and not failure else 0.0,
        holding=0.20 if holding else 0.0,
        light_grip=cfg.effort_weight * math.exp(-peak_normal / FORCE_SCALE_N) if holding else 0.0,
        shear=-cfg.shear_weight * excess / (excess + SHEAR_SCALE_N_S) if holding else 0.0,
        motion=-0.02 * min(1.0, float(np.mean((delta / 0.30) ** 2))),
        terminal=(TERMINAL_SCORE if success else -TERMINAL_SCORE) if done else 0.0,
    )
