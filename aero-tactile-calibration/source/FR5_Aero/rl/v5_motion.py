"""V5 D. Two-second pause above pickup before transport. Trajectory prior in seconds, with no object feedback or reward code."""
import numpy as np
from scipy.spatial.transform import Rotation
from task import START,HZ,reference
from upright import BASE_Q,arm_at,UPRIGHT

LIFT_AT=1.25
LIFTED=2.25
TRANSPORT=4.25
MOVE_END=5.65
DOWN_END=6.7
OPEN_AT=7.05
RETREAT_AT=7.85
RETRACTED=8.75
FINAL=9.35
TIMEOUT=12.
# World path: rotation about world Z for horizontal transport with fixed grasp.
def rz(rad):
    return Rotation.from_rotvec([0.,0.,rad])


def ramp(t,a,b):
    z=np.clip((t-a)/(b-a),0,1)
    return z*z*z*(10.-15.*z+6.*z*z)


def path(c,ready,goal,press_mm=.35):
    t=np.arange(round(FINAL*HZ)+2)/HZ
    up=ramp(t,LIFT_AT,LIFTED)
    move=ramp(t,TRANSPORT,MOVE_END)
    down=ramp(t,MOVE_END,DOWN_END)
    release=ramp(t,OPEN_AT,RETREAT_AT)
    retreat=ramp(t,RETREAT_AT,RETRACTED)
    z=.045*up-(.045+.001*press_mm)*down+(.065+.001*press_mm)*retreat
    arm=np.tile(BASE_Q,(len(t),1))
    arm[:,0]=c.start_rad+c.travel_rad*move
    arm[:,1:4]=arm_at(z)
    hand=np.tile(goal,(len(t),1))
    for i in range(round(.8*HZ)):
        hand[i]=reference(ready,goal,START+i)
        hand[i,5:]=reference(ready,goal,START+i-48)[5:]
    open_target=reference(ready,goal,START-48)
    open_target[5:]=reference(ready,goal,START-96)[5:]
    hand+=release[:,None]*(open_target-goal)
    return np.c_[arm,hand]


def object_frames(home,center,c):
    p=home[:3]+Rotation.from_quat(home[[4,5,6,3]]).apply(center)
    p[2]=.0601
    estimated=rz(c.start_rad).apply(p)
    actual=estimated+np.array([c.dx_mm,c.dy_mm,0.])*.001
    up=Rotation.from_quat(UPRIGHT[[1,2,3,0]])
    rotation=rz(c.start_rad+np.deg2rad(c.yaw_deg))*up
    goal=rz(c.travel_rad).apply(estimated)
    goal[2]=.060
    return actual,rotation.as_quat()[[3,0,1,2]],goal,rz(c.start_rad+c.travel_rad)*up
