"""Drop-in Grasp variant. Call reset_trial before supplying a seven-dimensional action."""
import numpy as np
from grip_task import Grasp,make_frame
from v5_rig import HAND_SCALE
from task import HZ,REPEAT
import control as C

class HandoffGrasp(Grasp):
    variant='increment'
    calibration_events=None
    @property
    def incremental(self):
        return self.variant in ('earlyinc','increment')

    def start(self,c,press_mm=.35):
        super().start(c,press_mm)
        if self.variant not in C.VARIANTS:raise ValueError(self.variant)
        if HZ!=C.HZ or REPEAT!=C.BLOCK or not np.array_equal(C.SIGN*C.LEGACY,HAND_SCALE):
            raise ValueError('Controller timebase or channel order changed')
        self.tip_trace=[];self.wrenches=[];self.com_trace=[];self.depth=[]
        solver=self.tactile.fast
        solve=solver.step
        def record(tip,obj,com,obj_com,dt):
            out=solve(tip,obj,com,obj_com,dt)
            _,depth,F,M,f,m=out
            self.tip_trace.append(tip[:,:7].copy())
            self.depth.append(depth)
            self.com_trace.append(np.vstack((com,obj_com)))
            self.wrenches.append(np.vstack((np.column_stack((F,M)),np.r_[f,m])))
            return out
        solver.step=record

    def close_to(self,c,threshold=12):
        if self.variant in ('fixed','earlyinc'):
            return super().close_to(c,threshold)
        self.start(c)
        self.forces=[];self.logs=[];self.poses=[];self.commands=[]
        self.gate_tick=0
        while len(self.logs)<600:
            k=len(self.logs)
            if k>=300:
                loads=np.array(self.logs[-REPEAT:])[:,14:19]
                self.prior[k:k+REPEAT,6:]=C.increment(self.last_command,C.acquire(loads),self.goal,self.tr.limits)
            reason=self.cycle(np.zeros(14))
            if reason:return reason
            loads=np.array(self.logs[-C.WINDOW:])[:,14:19]
            if C.contact_ready(loads,self.last_command,self.goal,self.tr.limits):
                self.gate_tick=len(self.logs)
                return ''
        return 'pregrasp_timeout'

    def reset_trial(self,c,gate=12,scale=1.7430617604303364,mode='calibrate'):
        self._cursor=4
        self._initial_history=True
        obs=super().reset_trial(c,gate,scale,mode)
        self._initial_history=False
        self.anchor=self.last_command.copy()
        if self.calibration_events is not None:
            self.events=self.calibration_events
        return obs

    def advance(self,a):
        if self.incremental and self.running:
            a=np.asarray(a,dtype=float)
            if a.shape!=(14,) or np.any(a[7:]!=0):
                raise ValueError('Only seven hand actuators are enabled')
            k=int(self.phase)
            if self.phase!=k:raise ValueError('Expected unmodified arm timing')
            self.prior[k:k+REPEAT,6:]=C.increment(self.last_command,a[:7],self.goal,self.tr.limits)
            # Base class now follows this bounded ramp without applying a second residual.
            a=np.zeros(14)
        yield from super().advance(a)

    def sense(self,f):
        if not self.incremental:
            return super().sense(f)
        if self._initial_history:
            index=self.gate_tick-(self._cursor-1)*REPEAT-1
            cmd=self.commands[index][6:]
            self._cursor-=1
        else:
            cmd=self.last_command
        self.history[:-1]=self.history[1:]
        self.history[-1],self.rate_prev,r=make_frame(f,self.tactile.axes,self.rate_prev,
                                                     C.position_feature(cmd,self.goal))
        return r

    def calibration_action(self):
        normal=np.asarray(self.logs[-REPEAT:])[:,14:19]
        v=C.request(normal,self.last_command,self.goal)
        return v if self.incremental else C.encode_fixed(v,self.last_command,self.anchor)

    def archive(self):
        out=super().archive()
        if len(self.depth)!=len(self.logs):raise RuntimeError('Contact trace length mismatch')
        return dict(**out,tip=np.array(self.tip_trace),depth=np.array(self.depth),
                    com=np.array(self.com_trace),wrench=np.array(self.wrenches),
                    gravity=self.gravity.detach().cpu().numpy(),mass_kg=float(self.view.get_masses().item()),
                    goal=self.goal,limits=self.tr.limits,anchor=self.anchor)
