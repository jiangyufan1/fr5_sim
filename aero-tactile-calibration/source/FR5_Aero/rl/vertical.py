"""One independent Kit/PhysX world. Shared trajectory only for the arm."""
import numpy as np
from v5_rig import Rig
from environment import AeroGrasp
from task import START,HZ,REPEAT,net_force
from v5_loads import _properties
from upright_suite import FLOOR
class Vertical(Rig):
    def _configure_object(self):
        AeroGrasp._configure_object(self)
        self.props=_properties(self,self.c)
        self.applied_z=0.
    def _external(self,k):
        if getattr(self,'active',False) and self.applied_z!=0:
            self.view.apply_forces_and_torques_at_position(force_data=self.target.new_tensor([[0.,0.,self.applied_z]]),
                    torque_data=None, position_data=None,indices=self.ix,is_global=True)
    def cycle(self,action):
        for t,f,F,N,bad,palm,obj,rel,ori,O in self.advance(action):
            self.last=(palm,obj,rel,ori)
            self.forces.append(f.copy())
            self.logs.append([t,self.rise_mm,self.bench.gap,self.bench.support,self.bench.tilt,
                int(bad),int(self.tactile.last_hit_table),max(F),self.applied_z,*F,*N])
            self.poses.append(np.r_[palm,obj])
            self.commands.append(np.r_[self.last_arm,self.last_command])
            if self.tactile.max_depth>.003:return "depth_limit"
            if bad:return 'outside_pad'
            if self.tactile.last_hit_table:return 'hand_table'
            if self.peak_sub>8:return 'overload'
            if self.tilt_sub>15:return 'tilt'
            if not self.valid_sub:return 'geometry'
        return ''
    def close_to(self,c,threshold=210):
        self.start(c)
        self.forces=[];self.logs=[];self.poses=[];self.commands=[]
        self.gate_tick=0
        for _ in range(50):
            reason=self.cycle(np.zeros(14))
            if reason:return reason
            counts=(np.asarray(self.forces[-REPEAT:])[...,2]>FLOOR).sum((1,2,3))
            if counts.min()>=threshold:
                self.gate_tick=len(self.forces)
                return ''
        return 'pregrasp_timeout'
    def archive(self):
        return dict(sensor_geometry="foundation_pose",sensor_subdivisions=16,
                    peak_depth_m=self.tactile.peak_depth,duplicate_contacts=self.tactile.native_steps,
                    taxels=np.asarray(self.forces,dtype=np.float32),physical=np.asarray(self.logs),
                    poses=np.asarray(self.poses),commands=np.asarray(self.commands),spawn=self.spawn,
                    axes=self.tactile.axes,gate_tick=np.int64(self.gate_tick))
