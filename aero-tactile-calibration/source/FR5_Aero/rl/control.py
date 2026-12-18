"""Seven-channel position integrator and pressure gate, SI, no simulator imports."""
import numpy as np
HZ = 480
BLOCK = 12
SIGN = np.array([-1.]*4+[1.,-1.,-1.])
SPEED = np.array([.002]*4+[.060,.0016,.0016])  # m/s, except abduction rad/s
LO = np.array([-.00085]*4+[-.02,-.00070,-.00060])
HI = np.array([ .00080]*4+[ .02, .00055, .00055])
NORM = np.maximum(abs(LO), abs(HI))
CABLE = [0,1,2,3,5,6]
LEGACY = np.array([.00038]*4+[.012,.00022,.00025])
MIN_FINGER = .05
MIN_TOTAL = 1.60
WINDOW = 24
MAX_GAP = .00015
TARGET = np.array([.42,.45,.39,.40,1.60])
VARIANTS = ('fixed','pregrasp','earlyinc','increment')
def vector(a):
    a=np.asarray(a,dtype=float)
    if a.shape!=(7,) or not np.isfinite(a).all():
        raise ValueError('Expected seven finite commands')
    return a

def position_feature(command,goal):
    return (vector(command)-goal)*SIGN/NORM

def bounds(goal,limits):
    lim=np.asarray(limits,dtype=float)
    if lim.shape!=(7,2) or not np.isfinite(lim).all():
        raise ValueError('Invalid transmission limits')
    a,b=goal+SIGN*LO,goal+SIGN*HI
    low=np.maximum(lim[:,0],np.minimum(a,b))
    high=np.minimum(lim[:,1],np.maximum(a,b))
    if not ((low<goal)&(goal<high)).all():
        raise ValueError('Nominal grasp outside transmission limits')
    return low,high

def increment(command,action,goal,limits,ticks=BLOCK):
    """Produce linearly interpolated targets. Zero action holds. No hidden integral."""
    q=vector(command)
    action=vector(action)
    if np.abs(action).max()>1.000001 or not isinstance(ticks,int) or ticks<=0:
        raise ValueError('Invalid action or tick count')
    low,high=bounds(goal,limits)
    if np.any((q<low-1.e-12)|(q>high+1.e-12)):
        raise ValueError('Handoff outside incremental envelope')
    step=SIGN*SPEED*action.clip(-1.,1.)/HZ
    return (q+np.arange(1,ticks+1)[:,None]*step).clip(low,high)

def contact_ready(normal,command,goal,limits):
    """Use contact on every digit, including the thumb, and the actual closure."""
    n=np.asarray(normal,float)
    if n.shape!=(WINDOW,5) or not np.isfinite(n).all():return False
    delta=(command-goal)*SIGN
    low,high=bounds(goal,limits)
    return bool((delta[CABLE]>=-MAX_GAP).all() and (n>=MIN_FINGER).all()
                and (n.sum(1)>=MIN_TOTAL).all()
                and (command>low+SPEED*.025).all() and (command<high-SPEED*.025).all())

def acquire(normal):
    """After nominal closure only, gently close weak digits, never follow a pulse."""
    n=np.mean(normal,axis=0)
    d=np.maximum((.105-n)/.10,0.)
    if n.sum()<MIN_TOTAL+.04:
        d=np.maximum(d, [.12]*5)
    return .5*np.r_[d[:4],0.,d[4],d[4]].clip(0.,1.)

def request(normal,command,goal):
    """Nonlearned, causal pressure regulator used solely to exercise both interfaces."""
    n=np.asarray(normal,float)
    if n.shape!=(BLOCK,5) or not np.isfinite(n).all():
        raise ValueError('Expected one complete block of tactile history')
    load=n.mean(0)
    e=(TARGET-load)/[.30,.30,.30,.30,.60]
    # Soft return to nominal prevents persistent pressure error from winding up
    # when a digit contacts the narrow edge of a hollow cup. Identical for all shapes.
    angle=.004*np.clip((load[3]-load[0])/.40,-1.,1.)
    desired=np.r_[.00012*e[:4].clip(-1,1),angle,.00009*np.clip(e[4],-1,1),.00009*np.clip(e[4],-1,1)]
    # An unloading index while the opposite two fingers carry load is a warning:
    # back off thumb flexion instead of pushing the contact onto the palm.
    relief=np.clip((.24-load[0])/.18,0.,1.)*np.clip((load[2]+load[3])/.30,0.,1.)
    desired[5:]=(1-relief)*desired[5:]+relief*np.array([-.00020,-.00008])
    return ((desired-(command-goal)*SIGN)/(.10*SPEED)).clip(-1.,1.)

def encode_fixed(rate,command,anchor):
    """Match the next block endpoint through the original 65 ms low-pass, when feasible."""
    gain=-np.expm1(-BLOCK/(HZ*.065))
    return ((command-anchor)*SIGN/LEGACY+SPEED*(BLOCK/HZ)*rate/(LEGACY*gain)).clip(-1.,1.)
