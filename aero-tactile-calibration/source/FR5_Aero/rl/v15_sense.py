"""Causal 25 ms readout. No object pose, mass, task clock or pulse labels."""
import numpy as np
from scipy.spatial.transform import Rotation
from foundation_world import BASIS
HZ=40
def block(raw,tip,palm):
    # Sum each pad in its own frame then rotate each substep via distal kinematics.
    f=raw.astype(np.float64).sum(axis=(2,3)) @ BASIS
    R=Rotation.from_quat(tip[...,[4,5,6,3]].reshape(-1,4))
    F=R.apply(f.reshape(-1,3)).reshape(f.shape)
    # Total reaction on the object, expressed in the inertial frame.
    reaction=-F.sum(1).mean(0)
    # Palm orientation and change, from the two causal ends of each 25 ms interval.
    q=Rotation.from_quat(palm[[0,-1]][:,[4,5,6,3]])
    up=q[-1].inv().apply([0.,0.,1.])
    omega=(q[-1]*q[0].inv()).as_rotvec()*(1920./47)
    vel=(palm[-1,:3]-palm[0,:3])*(1920./47)
    return np.r_[reaction,up,omega,vel].astype(np.float32)
def online(e,prev,count):
    raw=np.stack([x[0] for x in e.micro[-48:]])
    tips=np.stack(e.tip_trace[-48:])
    palms=np.stack([x[2] for x in e.micro[-48:]])
    f=block(raw,tips,palms)
    n=np.stack(e.logs[-12:])[:,14:19]
    for hit in (n>=.05):
        count[:]=(count+1)*hit
    accel=np.zeros(3) if prev is None else (f[-3:]-prev[9:12])*HZ
    return np.r_[f,accel,count/480.].astype(np.float32)
def reconstruct(z):
    p=z['physical'];end=len(p)
    count=np.zeros(5);out=[];last=None
    raw,tip,palm=z['raw'],z['tip'],z['palm_post']
    for t in range(int(z['gate_tick']),end+1,12):
        sl=slice(4*t-48,4*t)
        f=block(raw[sl],tip[sl],palm[sl])
        for hit in (p[t-12:t,14:19]>=.05):count=(count+1)*hit
        acc=np.zeros(3) if last is None else (f[9:12]-last[9:12])*HZ
        out.append(np.r_[f,acc,count/480.].astype(np.float32));last=f
    return np.array(out)
