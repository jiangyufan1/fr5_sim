"""Physics integration for FR5 V5. The arm and tendons are commanded through the old drive model."""
from dataclasses import replace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from environment import AeroGrasp
from upright import Workbench, BASE_Q, SIZES
from task import TaskConfig,START,HZ,REPEAT,DT,net_force
from v5_loads import Loads
from v5_motion import ramp,path,object_frames,FINAL,TIMEOUT,LIFT_AT,OPEN_AT,RETREAT_AT

# A1 calibration envelope around the hand trajectory. Units are m and rad.
HAND_SCALE=np.array([-.00038]*4+[.012,-.00022,-.00025])
ARM_SCALE=np.array([.0015]*3+[.010]*3)


class Table(Workbench):
    def select(self, seed):
        # The scene geometry is explicit, independent of the worker or reset order.
        super().select(1+self.env.cfg.objects.index(self.env.c.kind))

    def place(self):
        e=self.env
        xyz,quat,e.destination,e.orientation=object_frames(
            e.home.numpy(), e.case['center_m'],e.c)
        e.nominal=np.array(e.case['center_m'])
        e.spawn=xyz.copy()
        e.pos=e.target.new_tensor([xyz.tolist()])
        e.rot=e.target.new_tensor([quat.tolist()])
        e.box.write_root_state_to_sim(e.target.new_tensor([[*xyz,*quat,*([0.]*6)]]))


class Rig(AeroGrasp):
    def __init__(self):
        cfg=TaskConfig(sensor_geometry='foundation',objects=('box','round','hex','round_s','round_l','cup'),static_friction=(.70,.70),friction=(.60,.60),mode='array',pad_combine='min',
                       mass_g=(40.,40.),pulse_n=0.,jitter_mm=0.)
        super().__init__(cfg,False,bench_factory=Table)
        self.arm=[self.robot.joint_names.index('j'+str(j)) for j in range(1,7)]
        self.original_q=self.pre_q.clone()
        self.arm_targets=torch.empty((START+round(TIMEOUT*HZ)+REPEAT+1,6))
        self.active=False
        self.disturbance=Loads(self)

    def _configure_object(self):
        super()._configure_object()
        self.disturbance.reset(self.c)
        self.force_trace=[]
        self.weight_trace=[]

    def _external(self,k):
        if self.active and k>=START:
            self.disturbance.apply(self.phase/HZ)
            self.force_trace.append(self.disturbance.last_force_N)
            self.weight_trace.append(float(self.disturbance.weight_N))

    def _reference(self,k):
        if getattr(self,'active',False):
            return self.hand_cmd
        return super()._reference(k)

    def start(self,c,press_mm=.35):
        self.c=c
        self.cfg=replace(self.cfg,mass_g=(c.mass_g,)*2,friction=(c.dynamic_mu,)*2,
                         static_friction=(c.static_mu,)*2)
        self.prior=path(c,self.ready,self.goal,press_mm)
        self.arm_targets[:START]=torch.tensor(self.prior[0,:6],dtype=torch.float32)
        self.pre_q=self.original_q.clone()
        self.pre_q[0,self.arm[0]]+=c.start_rad
        self.active=False
        super().reset(seed=c.seed)
        assert self.bench.kind==c.kind
        self.active=True
        self.phase=0.
        self.adjust=np.zeros(14)
        self.correction=np.zeros(6)
        self.count_clip=0
        self.contact_pre=0
        self.last_command=self.prior[0,6:].copy()
        self.last_arm=self.prior[0,:6].copy()

    def advance(self,a):
        a=np.asarray(a,dtype=float)
        if a.shape!=(14,) or not np.isfinite(a).all() or np.abs(a).max()>1.00001:
            raise ValueError('Expected 14 finite actions in [-1,1]')
        # Filter the policy's deviations only. Linearly interpolate a single local IK
        # displacement across 12 physics ticks to avoid position target jumps.
        end_arm=self.adjust[7:13]+(1.-np.exp(-REPEAT*DT/.20))*(a[7:13]-self.adjust[7:13])
        q=self.prior[int(self.phase),:6].astype(np.float32)
        if np.any(end_arm):
            from v5_ik import correct
            # Preserve full local wrist authority in flight. Reduce it at both
            # table endpoints using only nominal path time, never support truth.
            phase_s=self.phase/HZ
            gain=.10+.90*float(ramp(phase_s,1.35,2.15)*(1.-ramp(phase_s,5.7,6.55)))
            correction=correct(q,end_arm*ARM_SCALE*gain).astype(float)-q
        else:
            correction=np.zeros(6)
        initial=self.correction.copy()
        for j in range(REPEAT):
            self.adjust+=(a-self.adjust)*(1.-np.exp(-DT/np.r_[[.065]*7,[.20]*6,.12]))
            # Normalized speed has a neutral value of one at zero policy command.
            scale=1.+.15*self.adjust[13]
            i=int(self.phase)
            prior=self.prior[i]+(self.phase-i)*(self.prior[i+1]-self.prior[i])
            self.correction=initial+(correction-initial)*((j+1)/REPEAT)
            target=prior[:6]+self.correction
            self.arm_targets[self.k]=torch.from_numpy(target)
            cmd=prior[6:]+self.adjust[:7]*HAND_SCALE
            self.hand_cmd=np.clip(cmd,*self.tr.limits.T)
            self.count_clip+=int(np.any(cmd!=self.hand_cmd))
            self.last_arm=target
            self.last_command=self.hand_cmd.copy()
            t=self.phase/HZ
            f,bad=self._tick()
            self.phase=min(FINAL*HZ,self.phase+scale)
            link=self.robot.data.body_link_state_w[0,self.links[0],:7].numpy().copy()
            obj=self.box.data.root_state_w[0].numpy().copy()
            R=Rotation.from_quat(link[[4,5,6,3]]).inv()
            O=Rotation.from_quat(obj[[4,5,6,3]])
            rel=R.apply(obj[:3]-link[:3])
            ori=R*O
            force=np.linalg.norm(net_force(f,self.tactile.axes),axis=1)
            normal=f[...,2].clip(min=0).sum(axis=(1,2))
            yield t,f,force,normal,bad,link,obj,rel,ori,O
            if self.phase>=FINAL*HZ:
                break
