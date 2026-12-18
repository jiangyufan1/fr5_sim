"""Exterior queries for an externally grasped rigid shell. No new rigid collision shape."""
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from foundation_world import PAD_ORIGIN
from foundation import SIZE
CORNERS=PAD_ORIGIN[:,None,:]+np.array(list(product([-.5,.5],[0.],[-.5,.5])))*np.insert(SIZE,1,0,axis=1)[:,None,:]

def sidewall():
    from cup_model import SIDES,RADIUS,HEIGHT,ring
    # The elastic query follows the first outer skin until release even if
    # a spring's unloaded point passes the inner surface. Never contact the caps.
    a=2.*np.pi*np.arange(SIDES)/SIDES
    return [np.vstack((ring(-HEIGHT/2,RADIUS,a),ring(HEIGHT/2,RADIUS,a)))]

def eligible(tip,obj,radius):
    rot=Rotation.from_quat(tip[:,[4,5,6,3]]).as_matrix()
    body=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix()
    p=(CORNERS@rot.transpose(0,2,1)+tip[:,None,:3]-obj[:3])@body
    d=rot[:,:,1]@body
    avg=p[:,:,1:].mean(1)
    u=avg/np.maximum(np.linalg.norm(avg,axis=1)[:,None],1.e-12)
    near=(p[:,:,1:]*u[:,None,:]).sum(-1).min(1)<=radius+.001+1.e-9
    outward=(p[:,:,1:]*d[:,None,1:]).sum(-1).min(1)>0
    axial=np.max(abs(p[:,:,0]),axis=1)+.003*np.abs(d[:,0])<.058
    return bool((~near|(outward&axial)).all())

def proximity(h,contacts,anchors):
    """Never ignore unknown separation, penetration or an actual impulse."""
    pts=[contacts[j] for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data)]
    fr=[anchors[j] for j in range(h.friction_anchors_offset,h.friction_anchors_offset+h.num_friction_anchors_data)]
    sep=[float(getattr(p,'separation',np.nan)) for p in pts]
    skip=bool(pts) and all(np.isfinite(s) and s>0 for s in sep) and all(not any(p.impulse) for p in pts+fr)
    return skip,min(sep,default=-1.),max((float(np.linalg.norm(p.impulse)) for p in pts+fr),default=0.)
