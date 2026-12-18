"""Independent 16-joint hand + rigid workpiece test with prescribed wrist motion.
Use the unmodified 480 Hz gate and 40 Hz seven-drive controller, no online policy.
"""
import numpy as np
import json,sys,ctypes as C,csv,hashlib
from pathlib import Path
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
S=D.parent/'FR5_Aero/rl'
sys.path.insert(0,str(S))
from upright import SIZES
from cup_model import RADIUS
from tendon import Transmission
from foundation import Material
from foundation_world import ConvexPadContact
from surface_foundation import FastFoundation
from upright_shapes import mesh
from shell_query import sidewall,eligible
from v5_cases import Case
import control
V=C.c_void_p
L=C.CDLL(str(D/'libstage.so'))
for f,at,rt in [(L.openstage,[C.c_char_p]+[C.c_double]*3,V),(L.closestage,[V],None),
                (L.initial,[V]*4,None),(L.position,[V]*5,None),(L.advance,[V]*4,C.c_int)]:
    f.argtypes=at;f.restype=rt
def ptr(a):
    assert a.flags.c_contiguous and a.dtype==np.float64
    return a.ctypes.data
def rot(a):return Rotation.from_quat(a[..., [4,5,6,3]])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
with (D/'full/results.csv').open() as f:
    known = {row['id']:row['sha256'] for row in csv.DictReader(f)}
roster=json.loads((S/'schedule.json').read_text())
tr=Transmission()
meta=json.loads((S.parent/'trial.json').read_text())
goal=np.array(meta['ctrl'])
ready=tr.initial.copy();ready[4]=goal[4]
def open_model(c,dt):
    handle=L.openstage(str(D/(c.kind+'.xml')).encode(),dt,c.mass_g/1000,c.dynamic_mu)
    if not handle:raise RuntimeError(c.kind)
    return handle

def make_pose(i,s):
    f=D/'full'/f'{i:02d}_orig.npz'
    assert sha(f)==known[f.stem]
    a=roster[i-1]['pulses'][0][0]
    with np.load(f,allow_pickle=False) as old:
        hand=old['poses'][:a,:7].astype(float)
        tips=old['tip'][:3].astype(float)
        obj=old['poses'][0,7:14].astype(float)
    # Use the same observed wrist pose sequence up to the first pulse. Then
    # command a fixed hold. No object pose, contact or future outcome is fed in.
    hand[np.r_[False,(hand[1:,3:]*hand[:-1,3:]).sum(1)<0],3:]*=-1
    t=np.arange(2040*s)/s-1.
    p=np.array([np.interp(t,np.arange(len(hand)),col) for col in hand.T]).T.copy()
    p[:,3:]/=np.linalg.norm(p[:,3:],axis=1,keepdims=True)
    obj[3:]/=np.linalg.norm(obj[3:])
    return p,tips,obj
