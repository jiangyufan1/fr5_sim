"""V5 A1/C1/C2/D1/D2 runtime adapter. No model inputs or controller changes.

Call reset after the selected body's ordinary _configure_object and before
settling. Call apply with pre-step path seconds from _external. At termination,
check metrics()['event_ok'] before computing the success reward.
"""
from math import isfinite

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cup_model import DRY_G, moments
from cup_water import Water
from upright import SIZES

from task import HZ, START
from v5_dynamics import ForceEvent, mass_properties
from v5_motion import LIFTED

RECOVERY_TICKS = HZ // 2
STRICT_TICKS = HZ // 10


def _properties(e, case):
    """Write body-frame COM and inertia about that COM, never move the geometry."""
    view, ix = e.view, e.ix
    if case.kind == 'cup':
        # The water's only coupling to the cup is the world-frame wrench.
        m = DRY_G * .001
        mass = torch.tensor([[m]], dtype=torch.float32)
        pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]], dtype=torch.float32)
        tensor = torch.from_numpy(np.diag(moments(m)).astype(np.float32).reshape(1, 9))
    else:
        shape = 'round' if case.kind in ('round_s', 'round_l') else case.kind
        props = mass_properties(shape, case.mass_g, case.com_z_mm, size_m=SIZES[case.kind],
                                ballast_fraction=.30 if case.stage == 'C1' else 0.)
        mass, pose, tensor = map(torch.from_numpy, props.physx())
    # Keep the exact A1 float32 scaling when the ordinary setup already did it.
    current = view.get_masses().clone()
    if torch.allclose(current, mass, rtol=2e-6, atol=1e-9):
        mass = current
    baseline = view.get_inertias().clone()
    if case.stage != 'C1' and torch.allclose(baseline, tensor, rtol=2e-6, atol=1e-12):
        tensor = baseline

    # Avoid changing a freshly configured uniform A1 body. If the selected
    # body had C1 ballast in a previous episode, reset its COM as well.
    if (case.stage == 'C1' or not torch.equal(current, mass)
            or not torch.equal(baseline, tensor)
            or not torch.equal(view.get_coms()[:, :3], pose[:, :3])):
        view.set_masses(mass, ix)
        view.set_coms(pose, ix)          # [xyz, qx, qy, qz, qw] in prim axes
        view.set_inertias(tensor, ix)    # column-major, expressed in prim axes
    # PhysX may choose a different but equivalent diagonalization. Compare the
    # actual tensor and translation, not a particular quaternion representation.
    m = view.get_masses().clone()
    c = view.get_coms()[:, :3].clone()
    I = view.get_inertias().clone()
    for name, actual, expected, atol in (
        ('mass', m, mass, 1e-9), ('COM', c, pose[:, :3], 1e-8), ('inertia', I, tensor, 1e-11)
    ):
        if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=1e-5, atol=atol):
            raise RuntimeError(f'PhysX {name} readback mismatch: {actual} vs {expected}')
    return dict(physx_mass_g=m.item()*1000., physx_com_mm=(c[0].double()*1000).tolist(),
                physx_diagonal_kg_m2=I[0, ::4].tolist())


def _recovery(history, start, stop):
    """Use the first uninterrupted post-event flight, never time spent on the table."""
    from v5_judge import COLUMNS
    x = np.asarray(history[start:stop+RECOVERY_TICKS], dtype=float)
    if not len(x):
        return False, 0, None

    def col(name):
        return x[:, COLUMNS.index(name)]

    force = x[:, COLUMNS.index('index_N'):COLUMNS.index('thumb_N')+1]
    carry = ((col('holding') == 1) & (col('placed') == 0) & (col('gap_mm') > 2.)
             & (col('support_N') <= .001) & (col('outside_pad') == 0) & (col('hand_table') == 0)
             & (col('drift_mm') < 5.) & (col('angle_deg') < 12.) & (col('tilt_deg') <= 15.)
             & (force.max(axis=1) <= 8.))
    duration = stop - start
    during = len(carry) >= duration and bool(carry[:duration].all())
    # Count consecutive acceptable ticks from the very first sample after the event.
    good = int(np.logical_and.accumulate(carry[duration:]).sum())
    # Strict recovery is a separate diagnostic, timing to the END of a 100 ms run.
    post = slice(duration, duration + good)
    strict = ((col('drift_mm')[post] < 2.) & (col('angle_deg')[post] < 4.))
    run = 0
    for tick, ok in enumerate(strict, 1):
        run = run + 1 if ok else 0
        if run >= STRICT_TICKS:
            return during, good, tick*1000./HZ
    return during, good, None


class Loads:
    """One reset per trial. Each pre-physics call appends one world-frame trace row."""

    def __init__(self, e):
        self.e = e
        self.last_force_N = 0.

    def reset(self, case):
        stage = case.stage
        if stage not in ('A1', 'C1', 'C2', 'D1', 'D2'):
            raise ValueError(f'Unexpected loading stage {stage}')
        if (stage == 'C1') != bool(case.com_z_mm):
            raise ValueError('Only C1 uses a nonzero COM offset')
        if (stage == 'D1') != (case.kind == 'cup'):
            raise ValueError('Only D1 uses the open cup')
        if stage == 'D2' and case.kind not in ('round', 'round_s', 'round_l'):
            raise ValueError('D2 requires a round solid')
        if stage != 'D1' and (getattr(case, 'added_ml', 0.) or getattr(case, 'initial_ml', 0.)):
            raise ValueError('Only D1 uses water')
        if stage in ('A1', 'C1') and any((case.force_N, case.delay_ticks, case.duration_ticks)):
            raise ValueError('Static trial includes a force event')

        self.case = case
        self.dynamic = stage in ('C2', 'D1', 'D2')
        self.water = self.nozzle = self._force = None
        self.added_ml = self.inside_ml = self.rate = 0.
        self.weight_N = .00981 * case.mass_g
        if stage in ('C2', 'D2'):
            event = ForceEvent(stage, case.force_N, case.delay_ticks, case.duration_ticks)
            self._force = self.e.target.new_tensor([event.world_N])
        elif stage == 'D1':
            if (case.initial_ml != 0 or case.mass_g != DRY_G or case.force_N != 0
                    or not 15 <= case.added_ml <= 40 or case.added_ml % .25
                    or type(case.delay_ticks) is not int or case.delay_ticks < 0
                    or type(case.duration_ticks) is not int or case.duration_ticks < 1):
                raise ValueError('D1 requires a dry 12 g cup, 15..40 mL and valid injection ticks')
            self.rate = case.added_ml * HZ / case.duration_ticks
            if self.rate > 120.:
                raise ValueError('D1 flow exceeds one particle per physics tick')
            xy = np.asarray(self.e.spawn[:2], dtype=float) - np.array([case.dx_mm, case.dy_mm])/1000.
            self.nozzle = np.r_[xy, .23]
            if not np.isfinite(self.nozzle).all():
                raise ValueError('Invalid nozzle position')
            self.water = Water(initial_ml=0., seed=case.seed, coupling='dynamic')
        self.properties = _properties(self.e, case)
        self.trigger_k = self.start_k = self.stop_k = None
        self.last_force_N = 0.
        self.ticks = 0
        self.trace = []

    def apply(self, phase):
        """Apply loads before advancing the dry body. Phase is in path seconds."""
        self.last_force_N = 0.
        k = int(self.e.k) - START
        if k < 0:
            return
        if k != len(self.trace) or not isfinite(phase) or phase < 0:
            raise RuntimeError(f'Invalid load step k={k}, expected {len(self.trace)}, phase={phase}')
        # First lifted sample arms an independent real-time clock. Do not rearm.
        if self.dynamic and self.trigger_k is None and phase >= LIFTED:
            self.trigger_k = k
            self.start_k = k + self.case.delay_ticks
            self.stop_k = self.start_k + self.case.duration_ticks
        active = self.start_k is not None and self.start_k <= k < self.stop_k
        force = torque = None
        if self.water is not None:
            # Integrate even after the nozzle stops. In-flight drops can still
            # enter, and retained water keeps acting during transfer and release.
            state = self.e.box.data.root_state_w[0].detach().cpu().numpy()
            rotation = Rotation.from_quat(state[[4, 5, 6, 3]]).as_matrix()
            f, t = self.water.step(state[:3], rotation, self.nozzle if active else None,
                                   self.rate if active else 0.)
            force = self.e.target.new_tensor(f).reshape(1, 3)
            torque = self.e.target.new_tensor(t).reshape(1, 3)
            self.added_ml = float(self.water.added_ml)
            self.inside_ml = float(self.water.inside_ml)
            if not 0 <= self.inside_ml <= self.added_ml <= self.case.added_ml:
                raise RuntimeError('Invalid water volume')
            # Judge only. Never add liquid mass to the PhysX rigid body.
            self.weight_N = .00981 * (self.case.mass_g + self.inside_ml)
        elif active:
            force = self._force
        if force is not None:
            self.e.view.apply_forces_and_torques_at_position(
                force_data=force, torque_data=torque, position_data=None,
                indices=self.e.ix, is_global=True)
        self.ticks += int(active)
        xyz = force[0].tolist() if force is not None else [0., 0., 0.]
        tau = torque[0].tolist() if torque is not None else [0., 0., 0.]
        self.last_force_N = xyz[1]
        self.trace.append([*xyz, *tau, self.added_ml, self.inside_ml])

    def metrics(self):
        """Report all-tick impulses, including any water reaction after inflow."""
        ok = not self.dynamic
        after = recovered = 0
        strict_ms = retention = None
        if self.stop_k is not None:
            hist = self.e.judge.hist
            after = max(0, len(hist) - self.stop_k)
            during, recovered, strict_ms = _recovery(hist, self.start_k, self.stop_k)
            ok = (len(self.trace) == len(hist) and self.ticks == self.case.duration_ticks
                  and during and recovered == RECOVERY_TICKS)
        if self.water is not None:
            retention = self.inside_ml / self.added_ml if self.added_ml else 0.
            ok = ok and self.added_ml == self.case.added_ml and retention >= .98
        impulse = np.asarray(self.trace, dtype=float).reshape(-1, 8)[:, 1:3].sum(axis=0)/HZ
        return dict(**self.properties, event_ok=bool(ok), event_trigger_k=self.trigger_k,
                    event_start_k=self.start_k, event_stop_k=self.stop_k, event_ticks=self.ticks,
                    event_impulse_y_Ns=float(impulse[0]), event_impulse_z_Ns=float(impulse[1]),
                    event_after_ticks=after, event_recovery_ticks=recovered,
                    event_recovery_ms=strict_ms, water_added_ml=self.added_ml,
                    water_inside_ml=self.inside_ml, retention=retention,
                    nozzle_m=self.nozzle.tolist() if self.nozzle is not None else None)
