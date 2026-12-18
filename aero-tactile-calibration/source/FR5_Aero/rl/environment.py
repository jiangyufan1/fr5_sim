"""One simulated FR5 + Aero Hand, Gymnasium API. Construct only after AppLauncher."""

import json
from pathlib import Path
import sys

from settings_shell import SUB
import gymnasium as gym
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent
sys.path.insert(0, str(ASSETS))
from settings import HOME_ARM, HAND_JOINTS, FINGERS
from tendon import Transmission
from task import (
    DT,
    HZ,
    REPEAT,
    PREP,
    START,
    FREE,
    LIFT,
    END,
    SCALE,
    DIRECTION,
    FLOOR_N,
    TaskConfig,
    arm_trajectory,
    reference,
    observed,
    LEGACY,
    TERMINAL_SCORE,
    legacy_score_interval,
    reward_terms,
    shear_update,
    stop_reason,
    net_force,
    completed,
)


class AeroGrasp(gym.Env):
    """Seven bounded residuals over the same pre-grasp, lift and hold trajectory."""

    metadata = {"render_modes": ["human"], "render_fps": 40}

    def __init__(self, cfg: TaskConfig, show=False, *, bench_factory=None):
        super().__init__()
        import carb
        import isaaclab.sim as sim
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from isaaclab.utils import math as M
        from robot_cfg import FR5_AERO_CFG
        from tactile import TactileArray
        from planar_tactile import PlanarArray

        self.foundation = cfg.sensor_geometry == "foundation"
        planar = self.foundation or cfg.sensor_geometry == "planar"
        if self.foundation:
            from foundation_isaac import FoundationArray, FoundationTableArray
        robot_cfg = FR5_AERO_CFG.copy()
        if planar:
            robot_cfg.spawn.usd_path = str(ASSETS / "fr5_aero_planar.usd")

        self.cfg = cfg
        self.math = M
        self.render_mode = "human" if show else None
        self.action_space = gym.spaces.Box(-1.0, 1.0, (7,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (cfg.obs_dim,), np.float32)
        if cfg.scene == "upright":
            from upright import TableArray, PlanarTableArray

            reader = FoundationTableArray if self.foundation else PlanarTableArray if planar else TableArray
            self.tactile = reader(
                cfg.rows, cfg.cols, DT/SUB, object_path="/World/Item_" + cfg.objects[0], pad_combine=cfg.pad_combine
            )
        else:
            reader = FoundationArray if self.foundation else PlanarArray if planar else TactileArray
            self.tactile = reader(cfg.rows, cfg.cols, DT/SUB, pad_combine=cfg.pad_combine)
        self.case = json.loads((ASSETS / "trial.json").read_text())
        self.ctx = sim.SimulationContext(sim.SimulationCfg(dt=DT/SUB, device="cpu", render_interval=REPEAT))
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        self.robot = Articulation(robot_cfg)
        self.bench = None
        if cfg.scene == "upright":
            from upright import Workbench

            self.bench = (bench_factory or Workbench)(self)
        else:
            self.box = RigidObject(
                RigidObjectCfg(
                    prim_path="/World/Box",
                    spawn=sim.CuboidCfg(
                        size=tuple(self.case["size_m"]),
                        activate_contact_sensors=True,
                        rigid_props=sim.RigidBodyPropertiesCfg(sleep_threshold=0.0),
                        collision_props=sim.CollisionPropertiesCfg(
                            contact_offset=self.tactile.object_offset_m, rest_offset=0.0
                        ),
                        mass_props=sim.MassPropertiesCfg(mass=self.case["mass_kg"]),
                        physics_material=sim.RigidBodyMaterialCfg(static_friction=1.1, dynamic_friction=1.0),
                        visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.05, 0.65, 0.68)),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 1.0, 1.0)),
                )
            )
        if self.foundation:
            self.tactile.prepare(self)
        self.tactile.install(self.ctx.stage)
        if show:
            sky = sim.DomeLightCfg(intensity=1900.0)
            sky.func("/World/Sky", sky)
            if self.bench:
                self.ctx.set_camera_view(eye=(-0.97, 0.45, 0.22), target=(-0.59, 0.055, 0.092))
            else:
                self.ctx.set_camera_view(eye=(-0.84, 0.22, 0.54), target=(-0.44, -0.10, 0.45))
        self.ctx.reset()
        self.robot.reset()
        self.box.reset()
        names, bodies = list(self.robot.joint_names), list(self.robot.body_names)
        if not self.robot.is_fixed_base or len(names) != 22 or len(bodies) != 28:
            raise RuntimeError("Unexpected robot or mount")
        self.hand = [names.index(k) for k in HAND_JOINTS]
        self.arm = [names.index(k) for k in ("j2", "j3", "j4")]
        self.links = [bodies.index("palm")] + [bodies.index("right_" + f + "_distal_link") for f in FINGERS]
        self.tr = Transmission()
        self.goal = np.array(self.case["ctrl"])
        self.ready = self.tr.initial.copy()
        self.ready[4] = self.goal[4]
        self.target = self.robot.data.default_joint_pos.clone()
        if self.bench:
            from upright import BASE_Q, arm_path

            self.arm_targets = torch.from_numpy(arm_path())
            self.target[0, [names.index(f"j{i}") for i in range(1, 7)]] = self.target.new_tensor(BASE_Q)
            self.target[0, self.arm] = self.arm_targets[0]
        else:
            self.arm_targets = torch.from_numpy(arm_trajectory(HOME_ARM))
        self.ix = torch.zeros(1, dtype=torch.int32)
        self.gravity = torch.tensor(self.ctx.cfg.gravity, dtype=torch.float32)
        self.dims = torch.tensor(self.case["size_m"], dtype=torch.float32)
        self.view = self.box.root_physx_view
        self.orig_mass = self.view.get_masses().clone()
        self.orig_inertia = self.view.get_inertias().clone()
        self.orig_material = self.view.get_material_properties().clone()
        self.tactile.subscribe()
        self.done = True
        self._prepare()

    def _advance(self, cmd, k):
        q = self.robot.data.joint_pos[0, self.hand].numpy()
        dq = self.robot.data.joint_vel[0, self.hand].numpy()
        tau = self.tr.torque(q, dq, cmd)
        self.target[0, self.arm] = self.arm_targets[k]
        self.robot.set_joint_position_target(self.target)
        self.robot.set_joint_effort_target(self.target.new_tensor(tau)[None, :], joint_ids=self.hand)
        self.robot.write_data_to_sim()
        if self.foundation:
            self.tactile.exchange(self)
        self.ctx.step(render=self.render_mode == "human" and k % REPEAT == 0)
        self.robot.update(DT/SUB)
        self.box.update(DT/SUB)

    def _prepare(self):
        # Cache only the contact-free approach. Each episode simulates the entire contact phase.
        r = self.robot
        r.write_joint_state_to_sim(self.target, torch.zeros_like(self.target))
        for i in range(HZ):
            self._advance(self.tr.initial + min(1.0, (i + 1) / 320) * (self.ready - self.tr.initial), i)
        self.home = r.data.body_link_state_w[0, self.links[0], :7].clone()
        for i in range(PREP):
            self._advance(self._reference(i), i)
        self.pre_q = r.data.joint_pos.clone()
        self.pre_v = r.data.joint_vel.clone()
        if self.bench:
            self.home = r.data.body_link_state_w[0, self.links[0], :7].clone()
        self.tactile.clear()

    def _configure_object(self):
        rng = self.np_random
        self.mass = float(rng.uniform(*self.cfg.mass_g)) * 0.001
        self.mu_static, self.mu = self.cfg.sample_friction(rng)
        self.pair_static, self.pair_dynamic = self.cfg.pad_pair(self.mu_static, self.mu)
        self.offset = rng.uniform(-1, 1, 3) * self.cfg.jitter_mm * 0.001
        self.pulse_start = int(rng.integers(LIFT + 60, END - 120))
        self.pulse_sign = float(rng.choice([-1, 1]))
        self.pulse_n = self.cfg.sample_pulse(rng)
        self.pulse_ticks = 0
        ratio = self.mass / self.case["mass_kg"]
        mat = self.orig_material.clone()
        mat[..., 0] = self.mu_static
        mat[..., 1] = self.mu
        self.view.set_masses(self.orig_mass * ratio, self.ix)
        self.view.set_inertias(self.orig_inertia * ratio, self.ix)
        self.view.set_material_properties(mat, self.ix)
        if not (
            torch.allclose(self.view.get_masses(), self.orig_mass * ratio)
            and torch.allclose(self.view.get_inertias(), self.orig_inertia * ratio)
            and torch.allclose(self.view.get_material_properties(), mat)
        ):
            raise RuntimeError("Failed to set payload properties")
        if self.bench:
            self.bench.place()
            return
        self.inertia = self.mass * (self.dims.square().sum() - self.dims.square()) / 12
        self.nominal = np.array(self.case["center_m"]) + self.offset
        self.pos, self.rot = self.math.combine_frame_transforms(
            self.home[None, :3],
            self.home[None, 3:7],
            self.target.new_tensor(self.nominal)[None, :],
            self.target.new_tensor([self.case["wxyz"]]),
        )
        fixture = torch.cat((self.pos, self.rot, self.target.new_zeros((1, 6))), 1)
        self.box.write_root_state_to_sim(fixture)

    def _external(self, k):
        # This temporary spring fixture disappears permanently at FREE.
        if not self.bench and k < FREE:
            m = self.math
            y = self.box.data.root_state_w
            r = y[:, 3:7]
            a = 90000.0 * (self.pos - y[:, :3]) - 435.0 * y[:, 7:10] - self.gravity
            axis = m.axis_angle_from_quat(m.quat_mul(m.quat_conjugate(r), self.rot))
            alpha = 90000.0 * axis - 435.0 * m.quat_apply_inverse(r, y[:, 10:13])
            self.view.apply_forces_and_torques_at_position(
                force_data=self.mass * m.quat_apply_inverse(r, a),
                torque_data=self.inertia * alpha,
                position_data=None,
                indices=self.ix,
                is_global=False,
            )
        elif self.pulse_n and self.pulse_start <= k < self.pulse_start + 48:
            # Optional 100 ms lateral test disturbance, world frame.
            f = self.pulse_sign * self.pulse_n
            self.pulse_ticks += 1
            self.view.apply_forces_and_torques_at_position(
                force_data=self.target.new_tensor([[0.0, f, 0.0]]),
                torque_data=None,
                position_data=None,
                indices=self.ix,
                is_global=True,
            )

    def _reference(self, k):
        cmd = reference(self.ready, self.goal, k)
        if self.bench:
            # Delay thumb flexion by 100 ms so it does not push a free-standing object away.
            cmd[5:] = reference(self.ready, self.goal, k - 48)[5:]
        return cmd

    def _tick(self):
        k = self.k
        self._external(k)
        cmd = self._reference(k)
        self.command = np.clip(
            cmd + DIRECTION * SCALE * self.cfg.residual_scale * self.residual,
            *self.tr.limits.T,
        )
        self._advance(self.command, k)
        link = self.robot.data.body_link_state_w[0, self.links, :7].numpy()
        force, bad = self.tactile.read(link[1:])
        if not np.isfinite(force).all() or not np.isfinite(link).all():
            raise FloatingPointError("Physics or contact report invalid")
        obj = self.box.data.root_state_w[0, :7].numpy()
        if not np.isfinite(obj).all():
            raise FloatingPointError("Payload state invalid")
        if self.bench:
            self.bench.tick(obj, k)
            if k == START - 1:
                self.release_z = float(obj[2])
        elif k == FREE - 1:
            self.release_z = float(obj[2])
        self.rise_mm = 0.0 if k < FREE else (float(obj[2]) - self.release_z) * 1000.0
        rel = Rotation.from_quat(link[0, [4, 5, 6, 3]]).inv().apply(obj[:3] - link[0, :3])
        self.drift_mm = float(np.linalg.norm(rel - self.nominal) * 1000.0)
        self.k += 1
        return force, bool(bad)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.robot.reset()
        if self.bench:
            self.bench.select(seed)
        self.box.reset()
        self.robot.write_joint_state_to_sim(self.pre_q, self.pre_v)
        self._configure_object()
        self.tactile.clear()
        if self.foundation:
            self.tactile.begin(self.pair_static, self.pair_dynamic)
        self.k = PREP
        self.residual = np.zeros(7)
        self.release_z = None
        self.n_free = 0
        self.n_loaded = 0
        self.n_bad = 0
        self.normal_integral = 0.0
        self.peak_force = 0.0
        self.shear_rates = []
        self.shear_by_digit = []
        self.shear_magnitude = np.zeros(5)
        self.shear_derivative = np.zeros(5)
        self.reward_sums = {}
        self.peak_normal = 0.0
        self.max_normal_integral = 0.0
        self.hold_force = []
        self.max_drift = 0.0
        self.done = False
        self.control_step = 0
        self.n_contacts = 0
        # Run 0.1 s of the final approach before exposing any control.
        while self.k < START:
            f, bad = self._tick()
            if bad or np.linalg.norm(f) > 0.001:
                raise RuntimeError("Reset is not contact-free. Check the specified pose jitter or grid.")
        if self.bench:
            self.bench.check_start()
        self.current = f.copy()
        self.last_shear = f[..., :2].copy()
        self.loads = np.zeros(5)
        return observed(self.cfg, self.tactile.axes, f, f, self.residual), self.conditions()

    def conditions(self):
        return dict(
            **(self.bench.stats() if self.bench else {}),
            mass_g=self.mass * 1000.0,
            friction=self.mu,
            static_friction=self.mu_static,
            pad_pair_static=self.pair_static,
            pad_pair_dynamic=self.pair_dynamic,
            offset_mm=(self.offset * 1000.0).tolist(),
            pulse_start_step=self.pulse_start,
            pulse_y_n=self.pulse_n * self.pulse_sign,
            pulse_ticks=self.pulse_ticks,
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset() before stepping an ended episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all() or np.max(abs(action)) > 1.000001:
            raise ValueError("Expected seven normalized residual actions")
        before = self.residual.copy()
        free = self.k >= FREE
        avg = np.zeros_like(self.current)
        contact = normal = peak_normal = 0.0
        all_loaded = True
        reason = ""
        for j in range(REPEAT):
            self.residual += (action - self.residual) * (1.0 - np.exp(-DT / 0.065))
            f, bad = self._tick()
            avg += f
            net = net_force(f, self.tactile.axes)
            load = np.linalg.norm(net, axis=1)
            active = load > FLOOR_N
            self.n_contacts += int(active.any())
            contact += active.mean()
            all_loaded = all_loaded and bool(active.all())
            compression = np.maximum(f[..., 2], 0.0)
            pressure = float(compression.sum())
            worst_normal = float(compression.sum(axis=(1, 2)).max())
            peak_normal += worst_normal
            normal += pressure
            self.peak_force = max(self.peak_force, float(load.max()))
            self.n_bad += int(bad)
            if free:
                self.n_free += 1
                self.n_loaded += int(active.all())
                self.normal_integral += pressure
                self.max_normal_integral += worst_normal
                self.peak_normal = max(self.peak_normal, worst_normal)
                if self.k > LIFT + HZ:
                    self.hold_force.append(worst_normal)
                self.max_drift = max(self.max_drift, self.drift_mm)
            reason = stop_reason(
                self.cfg.reward_version, free, all_loaded, bad, float(load.max()), self.rise_mm, self.drift_mm
            )
            if self.bench:
                if self.tactile.last_hit_table:
                    reason = "hand_table"
                elif self.bench.tilt > 15.0:
                    reason = "tip_over"
                elif self.k > LIFT + HZ and (self.bench.support > 0.001 or self.bench.gap <= 0):
                    reason = "table_support"
            if reason:
                break
        n = j + 1
        avg /= n
        self.loads = np.linalg.norm(net_force(avg, self.tactile.axes), axis=1)
        rate = float(np.linalg.norm(avg[..., :2] - self.last_shear) / (n * DT))
        self.last_shear = avg[..., :2].copy()
        self.shear_magnitude, self.shear_derivative = shear_update(
            avg, self.tactile.axes, self.shear_magnitude, self.shear_derivative, n * DT
        )
        digit_rate = float(np.abs(self.shear_derivative).max())
        if free:
            self.shear_rates.append(rate)
            self.shear_by_digit.append(digit_rate)
        prior = self.current
        self.current = avg
        self.control_step += 1
        obs = observed(self.cfg, self.tactile.axes, avg, prior, self.residual)
        self.done = bool(reason) or self.k >= END
        success = False
        if self.done:
            success = (
                completed(self.n_free, self.n_loaded, self.rise_mm, self.max_drift, self.n_bad) and not reason
            )
            if not reason:
                reason = (
                    "success"
                    if success
                    else ("contact_loss" if self.n_loaded < self.n_free else "pose_error")
                )
        delta = self.residual - before
        if self.cfg.reward_version == LEGACY:
            old = legacy_score_interval(
                self.cfg, free, contact / n, all_loaded, normal / n, rate, self.drift_mm, delta
            )
            terms = dict(
                legacy=old, terminal=(TERMINAL_SCORE if success else -TERMINAL_SCORE) if self.done else 0.0
            )
        else:
            terms = reward_terms(
                self.cfg,
                free,
                contact / n,
                all_loaded,
                peak_normal / n,
                digit_rate,
                delta,
                done=self.done,
                success=success,
            )
        reward = sum(terms.values())
        for key, value in terms.items():
            self.reward_sums[key] = self.reward_sums.get(key, 0.0) + value
        info = dict(
            tick=self.k,
            success=bool(success),
            reason=reason,
            loaded_fingers=int((self.loads > FLOOR_N).sum()),
            lift_mm=self.rise_mm,
            drift_mm=self.drift_mm,
            total_compression_N=normal / n,
            shear_rate_N_s=rate,
            max_digit_shear_rate_N_s=digit_rate,
            max_digit_normal_N=peak_normal / n,
            reward_terms=terms,
            **(
                dict(table_force_N=self.bench.support, tilt_deg=self.bench.tilt, clearance_mm=self.bench.gap)
                if self.bench
                else {}
            ),
            command=self.command.copy(),
            applied=self.residual.copy(),
        )
        if self.done:
            info["episode"] = dict(
                **self.conditions(),
                success=bool(success),
                reason=reason,
                steps=self.control_step,
                end_tick=self.k,
                end_finger_N=dict(zip(FINGERS, load.tolist())),
                lost_fingers=[f for f, x in zip(FINGERS, load) if x <= FLOOR_N] if reason == "contact_loss" else [],
                reward_sums=dict(self.reward_sums),
                max_digit_normal_mean_N=self.max_normal_integral / self.n_free if self.n_free else None,
                max_digit_normal_peak_N=self.peak_normal if self.n_free else None,
                hold_max_digit_normal_mean_N=float(np.mean(self.hold_force)) if self.hold_force else None,
                max_digit_shear_rms_N_s=float(np.sqrt(np.mean(np.square(self.shear_by_digit))))
                if self.shear_by_digit
                else None,
                lift_mm=self.rise_mm,
                max_drift_mm=self.max_drift,
                non_pad_ticks=self.n_bad,
                any_contact_ticks=self.n_contacts,
                free_ticks=self.n_free,
                five_loaded_ticks=self.n_loaded,
                peak_finger_N=self.peak_force,
                mean_compression_N=self.normal_integral / self.n_free if self.n_free else None,
                shear_rate_rms_N_s=float(np.sqrt(np.mean(np.square(self.shear_rates))))
                if self.shear_rates
                else None,
            )
        # Fixed task duration is part of the outcome. No artificial time-limit bootstrap.
        return obs, float(reward), self.done, False, info

    def close(self):
        self.tactile.close()
