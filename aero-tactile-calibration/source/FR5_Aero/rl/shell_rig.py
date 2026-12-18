"""The 480 Hz command and sensing clock is independent of the physics substeps."""
import numpy as np
from rig import HandoffGrasp
from vertical import Vertical
from shell_query import eligible
from cup_model import RADIUS
from task import START,DT,REPEAT,FREE
from settings_shell import SUB,K_SCALE,C_SCALE

class ShellGrasp(HandoffGrasp):
    def _advance(self,cmd,k):
        # Called only during the original no-contact initialization.
        for _ in range(SUB):
            super()._advance(cmd,k)

    def start(self,c,press_mm=.35):
        super().start(c,press_mm)
        if abs(self.ctx.get_physics_dt()-DT/SUB)>1.e-9:
            raise RuntimeError('Configured physical step was not applied')
        self.micro=[]
        self.object_pre=[]
        self.load=[]
        self.in_domain=[]
        sensor=self.tactile.fast
        solve=sensor.step
        def logged(tip,obj,com,obj_com,dt):
            assert abs(dt-DT/SUB)<1.e-11
            self.object_pre.append(obj[:7].copy())
            self.in_domain.append(c.kind!='cup' or eligible(tip,obj,RADIUS))
            result=solve(tip,obj,com,obj_com,dt)
            self.load.append(np.r_[sensor.interface_normal_N,sensor.negative_z_N,
                sensor.max_normal_depth_m,sensor.active_sites,sensor.sliding_sites,sensor.normal_changes])
            return result
        sensor.step=logged

    def _tick(self):
        # Hold each original actuator target for exactly 1/480 second. Recompute
        # the actuator torques, contact law and external wrench each physics step.
        k=self.k
        self.command=np.clip(self._reference(k),*self.tr.limits.T)
        if self.residual.any():raise RuntimeError('Unexpected external residual')
        data=[]
        for j in range(SUB):
            self._external(k)
            super()._advance(self.command,k)
            link=self.robot.data.body_link_state_w[0,self.links,:7].numpy().copy()
            f,bad=self.tactile.read(link[1:])
            x=self.box.data.root_state_w[0].numpy().copy()
            if not (np.isfinite(f).all() and np.isfinite(x).all() and np.isfinite(link).all()):
                raise FloatingPointError('Invalid physical sample')
            self.bench.tick(x[:7],k)
            peak=np.linalg.norm(f.sum(axis=(1,2)),axis=1).max()
            m=[peak,float(bad),float(self.tactile.last_hit_table),self.bench.support,self.applied_z,self.bench.tilt]
            data.append((f,m))
            if self.active:self.micro.append((f.astype(np.float32),x,link[0],m))
        if k==START-1:self.release_z=float(x[2])
        self.rise_mm=0. if k<FREE else (float(x[2])-self.release_z)*1000.
        self.k+=1
        self.bench.support=float(np.mean([m[3] for _,m in data]))
        self.tactile.last_hit_table=any(m[2] for _,m in data)
        if self.active:
            self.tactile.max_depth=max(self.depth[-SUB:])
            self.peak_sub=max(m[0] for _,m in data)
            self.tilt_sub=max(m[5] for _,m in data)
            self.valid_sub=all(self.in_domain[-SUB:])
        return np.mean([f for f,_ in data],axis=0),any(m[1] for _,m in data)

    def calibration_action(self):
        raise RuntimeError('V14 uses only the seven policy channels after pregrasp')

    def archive(self):
        data=Vertical.archive(self)
        raw,post,palm,mon=zip(*self.micro)
        a=np.asarray(self.load)
        assert len(a)==len(raw)==len(self.depth)==SUB*len(self.logs)
        return dict(**data,substeps=SUB,k_scale=K_SCALE,c_scale=C_SCALE,controller="sac_increment",
            tip=np.array(self.tip_trace),com=np.array(self.com_trace),wrench=np.array(self.wrenches),
            depth=np.asarray(self.depth),object_pre=np.array(self.object_pre),object_post=np.array(post),
            palm_post=np.array(palm),raw=np.asarray(raw),monitor=np.asarray(mon),in_domain=np.array(self.in_domain),
            interface_normal_N=a[:,:5],negative_projection_N=a[:,5:10],
            interface_depth_m=a[:,10],active_sites=a[:,11],sliding_sites=a[:,12],normal_changes=a[:,13],
            gravity=self.gravity.detach().cpu().numpy(),mass_kg=float(self.view.get_masses().item()),
            goal=self.goal,limits=self.tr.limits,anchor=self.anchor,
            nonpad_trace=np.array(self.tactile.nonpad_trace).reshape(-1,5))
