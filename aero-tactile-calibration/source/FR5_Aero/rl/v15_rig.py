"""V15. Only the inertial properties and prescribed arm path change."""
import json
import numpy as np
import torch
from cup_model import DRY_G, INNER
from grip_task import END, pulses
from shell_rig import ShellGrasp
from task import HZ, START
from v5_motion import ramp
import v15_mass as schedule


class AdaptiveGrasp(ShellGrasp):
    def reset_trial(self, c, gate=12, scale=1.7430617604303364, mode='calibrate'):
        p = self.plan
        if HZ!=480 or END!=schedule.END or DRY_G!=schedule.DRY_G or INNER<=schedule.RING_M:
            raise RuntimeError('Load model assumptions changed')
        if p['mass_g'] != c.mass_g or c.com_z_mm != 0.:
            raise ValueError('Inconsistent starting body')
        self.calibration_events = [tuple(event) for event in p['pulses']]
        if p['dynamic']:
            if self.calibration_events:
                raise ValueError('Loads and external pulses cannot be combined')
        elif self.calibration_events!=pulses(c) or p['ramps'] or p['transport_rad']:
            raise ValueError('V14 task changed')
        self._targets_g = schedule.mass_series(p)
        self._body_log = []
        return super().reset_trial(c,gate,scale,mode)

    def _read_body(self):
        mass = self.view.get_masses().item()*1000.
        tensor = self.view.get_inertias().detach().cpu().numpy().astype(float).reshape(3,3).T
        center = self.view.get_coms()[0,:3].detach().cpu().numpy().astype(float)
        return mass,tensor,center

    def _verify_body(self):
        mass,tensor,center = self._read_body()
        if not (abs(mass-self._set_g)<=1.e-5*self._set_g+1.e-6
                and np.max(np.abs(center))<=1.e-8
                and (np.abs(tensor-self._expected_I)<=1.e-11+1.e-5*np.abs(self._expected_I)).all()):
            raise RuntimeError(f'PhysX mass, inertia or COM mismatch: {mass}, {tensor}, {center} '
                               f'vs {self._set_g}, {self._expected_I}, origin')
        return mass,tensor,center

    def _set_body(self, grams):
        if grams==self._set_g:
            return
        self._set_g = grams
        self._expected_I = schedule.tensor_at(self.c.kind,grams,self._ref_g,self._ref_I)
        mass = torch.tensor([[grams*.001]],dtype=torch.float32)
        I = torch.from_numpy(self._expected_I.ravel(order='F').astype(np.float32).reshape(1,9))
        # Surplus material joins or leaves at the current local body velocity.
        # Never reset pose/velocity, override gravity or apply an extra weight.
        self.view.set_masses(mass,self.ix)
        self.view.set_inertias(I,self.ix)
        self.mass = grams*.001
        self._verify_body()

    def _configure_object(self):
        # Vertical._properties checked the whole reference tensor, restoring
        # the 12 g dry cup even when the initial episode is preloaded.
        super()._configure_object()
        self._ref_g = DRY_G if self.c.kind=='cup' else self.c.mass_g
        self._ref_I = self._read_body()[1]
        self._set_g = self._ref_g
        self._expected_I = self._ref_I
        self._verify_body()
        self._set_body(self.c.mass_g)
        mass,I,com = self._verify_body()
        self.props.update(physx_mass_g=mass,physx_com_mm=(com*1000).tolist(),
                          physx_diagonal_kg_m2=np.diag(I).tolist())

    def start(self,c,press_mm=.35):
        super().start(c,press_mm)
        angle = self.plan['transport_rad']
        if angle:
            t = np.arange(len(self.prior))/HZ
            self.prior[:,0] += angle*(ramp(t,2.25,3.25)-ramp(t,3.25,4.25))

    def _tick(self):
        if not self.active:
            return super()._tick()
        k = self.k-START
        if k!=len(self._body_log) or k!=self.phase:
            raise RuntimeError('Load clock drift')
        # One mass held for all four physical substeps. Verify after the
        # physics solve as well as immediately after each property change.
        self._set_body(float(self._targets_g[k]))
        out = super()._tick()
        self._body_log.append(self._verify_body())
        return out

    def archive(self):
        data = super().archive()
        n = len(self._body_log)
        if n!=len(self.logs):
            raise RuntimeError('Missing physical load samples')
        g,I,com = zip(*self._body_log)
        data.update(mass_trace_g=np.asarray(g),mass_target_g=self._targets_g[:n],
                    inertia_trace_kg_m2=np.asarray(I),com_trace_m=np.asarray(com),
                    reference_mass_g=self._ref_g,reference_inertia_kg_m2=self._ref_I,
                    mass_plan_json=json.dumps(self.plan,sort_keys=True),
                    transport_rad=self.plan['transport_rad'])
        return data
