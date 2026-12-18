"""Upright pregrasp -> action -> lift & survive two opposite vertical disturbances."""
import numpy as np
from task import HZ,REPEAT
from vertical import Vertical
from shear_terms import vector_forces,rates,reward,smooth_max,participation,WINDOW,normal_impulse
from upright_suite import case,FLOOR
from v5_motion import LIFT_AT,LIFTED
from v5_rig import HAND_SCALE
END=2040    # 4.25 s from closure start, 2.0 s after nominal lift
NFRAME=947
HISTORY=4
def pulses(c):
    # Independent exogenous force schedule, balanced order within each cohort.
    rng=np.random.default_rng(10**6+c.seed)
    down,up=-float(rng.uniform(.50,1.55)),float(rng.uniform(.40,1.55))
    z=[down,up] if ((c.index-1)//4+c.index)%2 else [up,down]
    onsets=[int(rng.integers(1176,1261)),int(rng.integers(1572,1669))]
    return [(a,a+int(rng.integers(96,205)),b) for a,b in zip(onsets,z)]
def make_frame(f,axes,prev,adjust):
    """XYZ taxels; per-finger tangential resultant, derivative, norm and normal; commands."""
    v=vector_forces(f,axes)
    dt=REPEAT/HZ
    dv=(v-prev)/dt
    rate=rates(v,prev,dt)
    normal=np.maximum(f[...,2],0).sum((1,2))
    values=np.concatenate((np.arcsinh(f.ravel()/.10),np.arcsinh(v.ravel()/.10),
        np.arcsinh(dv.ravel()/2.),np.arcsinh(rate/2.),np.arcsinh(normal),adjust))
    assert values.shape==(NFRAME,)
    return values.astype(np.float32),v,rate

class Grasp(Vertical):
    def _external(self,k):
        if getattr(self,'running',False):
            tick=int(self.phase)
            self.applied_z=next((z for a,b,z in self.events if a<=tick<b),0.)
        super()._external(k)
    def cycle(self,action):
        return super().cycle(action)
    def reset_trial(self,c,gate,scale,mode):
        self.running=False
        self.events=pulses(c)
        self.scale=scale
        self.gate=gate
        self.mode=mode
        self.reason=self.close_to(c,gate)
        self.history=np.zeros((HISTORY,NFRAME),np.float32)
        self.actions=[]; self.rate_log=[]; self.alive_log=[]; self.reward_log=[];self.observations=[]
        self.participation_log=[];self.impulses=[]
        self.poses_delta=[(0.,0.)]*len(self.logs)
        self.air=0;self.lifted=False;self.flying=False;self.offset=None
        self.rate_prev=np.zeros((5,3))
        if self.reason:return None
        # Stop the preclosure at exactly the threshold. The RL handoff does not
        # complete the rest of the grasp via a hidden reference trajectory.
        self.prior[self.gate_tick:,6:]=self.last_command
        self.running=True
        for i in range(self.gate_tick-HISTORY*REPEAT,self.gate_tick,REPEAT):
            if i>=0:self.sense(np.mean(self.forces[i:i+REPEAT],axis=0))
        return self.history.ravel().copy()
    def sense(self,f):
        self.history[:-1]=self.history[1:]
        self.history[-1],self.rate_prev,r=make_frame(f,self.tactile.axes,self.rate_prev,
                                                   self.adjust[:7])
        return r
    def step_trial(self,a):
        before=len(self.logs)
        self.actions.append(a.copy())
        reason=self.cycle(np.r_[a,np.zeros(7)])
        active=0
        for k in range(before,len(self.logs)):
            row=self.logs[k]
            t,rise,gap,support=row[:4]
            pose=self.poses[k]
            from scipy.spatial.transform import Rotation
            R=Rotation.from_quat(pose[[4,5,6,3]]).inv()
            O=Rotation.from_quat(pose[[11,12,13,10]])
            rel=R.apply(pose[7:10]-pose[:3])
            axis=R.apply(O.apply([1.,0.,0.]))
            dx=ang=0.
            if t<LIFT_AT or self.offset is None:
                self.offset=rel,axis
            else:
                dx=float(np.linalg.norm(rel-self.offset[0])*1000)
                ang=float(np.degrees(np.arccos(np.clip(axis@self.offset[1],-1.,1.))))
                if dx>=5.:reason=reason or 'translation'
                if ang>=12.:reason=reason or 'rotation'
                airborne=gap>2 and support<=.001
                self.air=self.air+1 if airborne else 0
                self.flying|=self.air>=24
                self.lifted|=self.flying and rise>=40.
                if self.flying and (gap<=0 or support>.001):reason=reason or 'touchdown'
                if t>=LIFTED and not self.lifted:reason=reason or 'lift'
                if t>=LIFTED and rise<35.:reason=reason or 'drop'
                if self.lifted and airborne:active+=1
            self.poses_delta.append((dx,ang))
        if len(self.logs)-before!=REPEAT:reason=reason or 'incomplete'
        rr=self.sense(np.mean(self.forces[before:],axis=0))
        alive=active/REPEAT if not reason else 0.
        # Use the same measured per-finger forces as the raw physics archive.
        # Score both terms on exactly the same ticks, excluding the pregrasp.
        assert REPEAT == WINDOW
        normal=[row[14:19] for row in self.logs[before:]]
        coverage=participation(normal)
        succeeded=not reason and len(self.logs)>=END
        force_ns=normal_impulse(normal, HZ)
        score=float(reward(alive,coverage,force_ns=force_ns,prelift=not self.lifted,
                           failed=bool(reason),succeeded=succeeded))
        self.impulses.append(force_ns)
        self.participation_log.append(coverage)
        self.rate_log.append(rr)
        self.alive_log.append(alive)
        self.reward_log.append(score)
        self.reason=reason or ('survived' if succeeded else '')
        return self.history.ravel().copy(),score,bool(self.reason)
    def save(self,folder):
        from hashlib import sha256
        data=self.archive()
        p=data['physical']; c=self.c
        ret=np.asarray(self.reward_log)
        a=np.asarray(self.alive_log)
        d=np.asarray(self.poses_delta)
        rates=np.asarray(self.rate_log).reshape(-1,5)
        soft=smooth_max(rates,self.scale)
        path=folder/f'{c.index:02}_{c.kind}.npz'
        np.savez_compressed(path,**data,delta=d,action=np.asarray(self.actions).reshape(-1,7),
            rates=rates,soft=soft,alive=a,reward=ret,participation=np.asarray(self.participation_log),
            events=np.asarray(self.events),s0=self.scale,
            gate=self.gate,observation=np.asarray(self.observations,dtype=np.float32).reshape(-1,NFRAME*HISTORY),activation_floor=FLOOR,final_target=self.last_command,normal_impulse_Ns=np.asarray(self.impulses))
        ns=(data['taxels'][...,2]>FLOOR).sum((1,2,3))
        mask=(a>0)
        return dict(**c.record(),mode=self.mode,reason=self.reason,success=self.reason=='survived',
            gate=self.gate,gate_tick=int(self.gate_tick),gate_count=int(ns[self.gate_tick-REPEAT:self.gate_tick].min()) if self.gate_tick else 0,
            peak_count=int(ns.max()),ticks=len(p),steps=len(ret),return_total=float(ret.sum()),rewarded_s=float(a.sum()/40),
            soft_N_s=float(soft[mask].mean()) if mask.any() else None,
            smax_N_s=float(rates[mask].max(1).mean()) if mask.any() else None,
            peak_N=float(p[:,7].max()),max_lift_mm=float(p[:,1].max()),lifted=bool(self.lifted),
            drift_mm=float(d[:,0].max()),angle_deg=float(d[:,1].max()),
            normal_N=float(np.mean(p[1080:,14:19].sum(1))) if len(p)>1080 else None,
            full_events=sum(int(len(p)>=b)for a0,b,z in self.events),up_N=float(p[:,8].max()),down_N=float(p[:,8].min()),
            event_plan=self.events,sha256=sha256(path.read_bytes()).hexdigest(),**self.props)
