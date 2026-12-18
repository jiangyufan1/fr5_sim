"""V5 object-stability physics-rate judge. No decisions or control commands are sent to the actor."""
from collections import deque
import numpy as np
from task import HZ,FLOOR_N
from v5_motion import FINAL,TIMEOUT,LIFT_AT,LIFTED,MOVE_END,OPEN_AT

COLUMNS=('phase_s','rise_mm','gap_mm','support_N','tilt_deg','drift_mm','angle_deg',
         'landing_error_mm','yaw_error_deg','retreat_mm','outside_pad','hand_table',
         'vertical_speed_mm_s','speed_mm_s','spin_deg_s',
         'index_N','middle_N','ring_N','pinky_N','thumb_N',
         'index_normal','middle_normal','ring_normal','pinky_normal','thumb_normal',
         'active_taxel','holding','placed','progress','risk_position','risk_rotation','active_digits')


class Judge:
    def __init__(self,c,travel_mm):
        self.c=c
        self.travel_mm=travel_mm
        self.weight=.00981*c.mass_g
        self.hist=[]
        self.last=deque(maxlen=48)
        self.air=self.held=self.digit_total=0
        self.min_digits=None
        self.peak=self.drift=self.angle=self.lift=self.progress=self.sum_normal=0.
        self.picked=self.placed=self.opened=self.flying=False
        self.reference=self.land_palm=None
        self.pickup_s=self.land_s=self.release_s=None
        self.previous=(0.,0.)
        self.reason=''

    def sample(self,t,rise,gap,support,tilt,drift,angle,xy,yaw,retreat,bad,hit,vz,speed,spin,
               loads,normal,contact):
        # Diagnostic only. No lower force bound or finger count is used to judge a grasp.
        digits=int(np.count_nonzero(loads>FLOOR_N))
        peak=float(loads.max())
        self.peak=max(self.peak,peak)
        self.lift=max(self.lift,rise)
        hold=t>=LIFT_AT and not self.placed
        riskx=riskr=0.
        stop=''
        if bad: stop='outside_pad'
        elif hit: stop='hand_table'
        elif peak>8.: stop='force_limit'
        elif tilt>15.: stop='tilt'
        elif rise < -12.: stop='drop'
        if hold:
            self.drift=max(self.drift,drift)
            self.angle=max(self.angle,angle)
            self.held+=1
            self.min_digits=digits if self.min_digits is None else min(self.min_digits,digits)
            self.digit_total+=digits
            self.sum_normal+=float(normal.sum())
            if drift>=5:stop=stop or 'translation'
            if angle>=12:stop=stop or 'rotation'
            self.air=self.air+1 if gap>2. and support<=.001 else 0
            self.flying |= self.air>=24
            if self.flying and rise>=40.:
                if not self.picked:self.pickup_s=(len(self.hist)+1)/HZ
                self.picked=True
            if t>=LIFTED+.15 and not self.picked:stop=stop or 'lift'
            touched=support>.001 or gap<=0.
            if self.flying and touched and (t<MOVE_END or xy>10.):
                stop=stop or 'premature_contact'
            if self.picked and t>=MOVE_END and xy<=10. and abs(gap)<=.5 and abs(vz)<10.:
                self.last.append(support)
            else:
                self.last.clear()
            if len(self.last)==48 and sum(self.last)/48>=.8*self.weight:
                self.placed=True
                self.land_s=(len(self.hist)+1)/HZ
            if t>=OPEN_AT and not self.placed:stop=stop or 'no_support_before_open'
            # Hand-relative risks. Relative motion is measured even if every finger is loaded.
            dx,da=self.previous
            riskx=min(1.,(drift/3.)**2+(.25*max(0.,drift-dx)/.05 if drift>2. else 0.))
            riskr=min(1.,(angle/7.)**2+(.25*max(0.,angle-da)/.15 if angle>4. else 0.))
            self.previous=drift,angle
            # Only the object's actual lift earns the first quarter of progress.
            if self.flying:
                self.progress=max(self.progress,.25*min(1.,max(0.,rise/40.)))
            if self.picked:
                self.progress=max(self.progress,.25+.45*max(0.,1.-xy/self.travel_mm))
            if self.placed:self.progress=.85
        elif self.placed:
            if gap>2.:stop=stop or 'relift'
            if not contact and not self.opened:
                self.opened=True
                self.release_s=(len(self.hist)+1)/HZ
            if self.opened and not contact:
                self.progress=max(self.progress,.85+.15*min(1.,retreat/50.))
        self.hist.append((t,rise,gap,support,tilt,drift,angle,xy,yaw,retreat,bad,hit,vz,speed,spin,
                          *loads,*normal,contact,hold,self.placed,self.progress,riskx,riskr,digits))
        self.reason=stop
        return stop

    def finish(self,phase):
        if self.reason:return True
        if phase<FINAL*HZ and len(self.hist)<round(TIMEOUT*HZ):return False
        x=np.asarray(self.hist[-HZ//2:])
        if phase<FINAL*HZ:self.reason='timeout'
        elif not self.placed:self.reason='no_placement'
        elif not self.opened or x[:,25].any():self.reason='not_released'
        elif x[:,9].min()<50.:self.reason='no_retreat'
        elif x[:,7].max()>10.:self.reason='missed_target'
        elif x[:,8].max()>8.:self.reason='yaw_error'
        elif x[:,4].max()>5.:self.reason='tilt_final'
        elif x[:,13].max()>=10. or x[:,14].max()>=5.:self.reason='unstable'
        elif np.abs(x[:,2]).max()>.5 or x[:,3].mean()<.8*self.weight:self.reason='unsupported'
        else:self.reason='success'
        return True

    def report(self):
        row=self.hist[-1]
        ok=self.reason=='success'
        return dict(**self.c.record(),task_success=ok,
          duration_s=len(self.hist)/HZ,reason=self.reason,peak_N=self.peak,max_drift_mm=float(self.drift),
          max_angle_deg=float(self.angle),max_lift_mm=float(self.lift),retreat_mm=float(row[9]),
          landing_error_mm=float(row[7]),yaw_error_deg=float(row[8]),final_tilt_deg=float(row[4]),
          holding_ticks=self.held,min_active_digits=self.min_digits,
          mean_active_digits=self.digit_total/self.held if self.held else None,
          pickup_ok=bool(self.picked),placed=bool(self.placed),released=bool(self.opened),
          pickup_s=self.pickup_s,place_s=self.land_s,release_s=self.release_s,
          mean_normal_N=self.sum_normal/self.held if self.held else None,progress=float(self.progress))
