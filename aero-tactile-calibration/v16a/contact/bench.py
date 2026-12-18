"""Independent, displacement-controlled orientation test. All dimensions SI."""
from itertools import product
from common import *
from settings import PAD_M, THUMB_PAD_M, FINGERS
from v15_sense import block
from foundation_world import _frame

MAT = Material(static=.65,dynamic=.55)
D = .0001
HEIGHT = .010
T = 24
PADS = [PAD_M]*4+[THUMB_PAD_M]
OFFSET = np.array([np.array(c)-[0,h[1],0] for h,c in PADS])
PITCH = np.array([2*np.array(h)[[0,2]]/[6,10] for h,c in PADS])
AREA = PITCH.prod(axis=1)*60
CENTRES = np.column_stack([np.arange(-2,3)*.025,np.zeros((5,2))])
UP = np.diag([1.,-1.,-1.])
ATTITUDES = {'up':UP,'down':np.eye(3),
             'sideX':Rot.from_euler('y',-90,degrees=True).as_matrix(),
             'sideY':Rot.from_euler('x',90,degrees=True).as_matrix(),
             'inclined':Rot.from_euler('zyx',[28,49,140],degrees=True).as_matrix(),
             'oblique':Rot.from_euler('zyx',[150,-30,48],degrees=True).as_matrix()}
MOTIONS = {'static':(0,0),'+x':(1,0),'-x':(-1,0),'+y':(0,1),'-y':(0,-1),'diag':(.6,-.8)}

def quat(R):
    return Rot.from_matrix(R).as_quat()[[3,0,1,2]]
def foundation(w=.075,h=.050):
    box = np.array(list(product([-1.,1.], repeat=3)))*[w,h,HEIGHT]
    return FastFoundation([ConvexPadContact(box)],MAT)
def step(sim,R,xy=(0.,0.),velocity=(0.,0.),omega=(0.,0.,0.),depth=D):
    # Geometric prescription without importing the evaluator's BASIS or its PAD_ORIGIN.
    # Distal +Y points into the pad. Distal +Z is the direction of increasing row.
    distal = np.column_stack([R[:,0],R[:,2],-R[:,1]])
    tip = np.zeros((5,13))
    tip[:,:3] = CENTRES@R.T - OFFSET@distal.T
    tip[:,3:7] = quat(distal)
    tip[:,7:10] = np.cross(omega,tip[:,:3])
    tip[:,10:] = omega
    obj = np.r_[R@np.r_[xy,depth-HEIGHT],quat(R),np.zeros(3),omega]
    obj[7:10] = np.cross(omega,obj[:3])+R@np.r_[velocity,0.]
    raw, penetration, F, M, f, m = sim.step(tip,obj,tip[:,:3],obj[:3],DT)
    return tip,obj,raw,F,M,f,m

def axes(tip):
    org, rows = _frame(tip)
    x,z = rows[:,0], rows[:,2]
    code = np.column_stack([x,z])
    return org,code,np.stack([x,np.cross(z,x),z],axis=-1)
def pack(path,records,fields):
    np.savez_compressed(HERE/path, **{k:np.stack(v) for k,v in zip(fields,zip(*records))})

def static():
    rec,rows = [],[]
    sim = foundation()
    for fixture,R in ATTITUDES.items():
        for motion,direction in MOTIONS.items():
            sim.reset()
            v = .003*np.array(direction)
            for t in range(1,T+1):
                tip,obj,raw,F,M,f,m = step(sim,R,t*DT*v,v)
                assert sim.sliding_sites==0
                assert sim.active_sites==5*160*96
            org,code,Q = axes(tip)
            stress = np.r_[(MAT.kt*T*DT+MAT.ct)*v, MAT.kn*D]
            local = AREA[:,None]*stress
            target = local@R.T
            expectM = np.cross(CENTRES@R.T-tip[:,:3],target)
            expectm = np.cross(CENTRES@R.T-obj[:3],-target).sum(0)
            rec.append((R,tip,obj,code,raw,F,M,f,m,local))
            for i, finger in enumerate(FINGERS):
                rows.append(dict(pose=fixture,motion=motion,pad=finger,
                    normal_up=-Q[i,2,2],normal_expected=-R[2,2],
                    origin_m=maxabs(org[i]-CENTRES[i]@R.T),
                    frame=maxabs(Q[i]-R),orthogonality=maxabs(Q[i].T@Q[i]-np.eye(3)),
                    determinant_error=abs(float(np.linalg.det(Q[i]))-1),
                    cell_N=maxabs(raw[i]-local[i]/60),sensor_N=maxabs(raw[i].sum((0,1))-local[i]),
                    world_N=maxabs(F[i]-target[i]),pad_moment_Nm=maxabs(M[i]-expectM[i]),
                    reaction_N=maxabs(f+target.sum(0)),reaction_moment_Nm=maxabs(m-expectm)))
    sim.reset()
    _,_,empty,*_ = step(sim,UP,depth=-D)
    save_csv('static.csv',rows)
    pack('static.npz',rec,'R tip obj code raw F M f m local_expected'.split())
    worst = {k:max(row[k] for row in rows) for k in list(rows[0])[5:]}
    return dict(n=len(rec),finger_cases=len(rows),no_contact_N=maxabs(empty),worst=worst,
                passed=max(list(worst.values())[:4])<1e-10 and max(worst.values())<1e-9 and maxabs(empty)==0)

def points():
    records,rows = [],[]
    for k,(px,py) in enumerate(PITCH):
        sim = foundation(px/4,py/4)
        for i,j in product(range(10),range(6)):
            xy = CENTRES[k,:2]+[(j+.5-3)*px,(5-i-.5)*py]
            sim.reset()
            tip,obj,raw,*_ = step(sim,UP,xy)
            mask = np.zeros_like(raw)
            mask[k,i,j,2] = px*py*.25*MAT.kn*D
            records.append((k,i,j,tip,obj,raw,mask[k,i,j,2]))
            rows.append(dict(finger=FINGERS[k],row=i,col=j,load_N=raw[k,i,j,2],expected_N=mask[k,i,j,2],
                             peak_index=int(raw[...,2].argmax()),err_N=maxabs(raw-mask),
                             off_target_N=maxabs(raw[mask==0])))
    save_csv('points.csv',rows)
    pack('points.npz',records,'k i j tip obj raw expected'.split())
    return dict(n=len(rows),max_err_N=max(r['err_N'] for r in rows),max_off_target_N=max(r['off_target_N'] for r in rows),
                correct=sum(i==r['peak_index'] for i,r in enumerate(rows)),
                passed=all(i==r['peak_index'] and r['err_N']<1e-9 for i,r in enumerate(rows)))

def rotation():
    sim = foundation()
    v = np.array([.003,0.])
    for t in range(1,T+1):
        step(sim,UP,t*DT*v,v)
    records, rows = [],[]
    target = AREA[:,None]*np.r_[MAT.kt*T*DT*v,MAT.kn*D]
    # Include t=0 separately as the post-damping, pre-rotation reference.
    omega = np.array([0,np.pi*2,0])
    for t in range(481):
        R = Rot.from_rotvec(omega*DT*t).as_matrix()@UP
        tip,obj,raw,F,M,f,m = step(sim,R,T*DT*v,omega=omega)
        _,code,Q = axes(tip)
        local = raw.sum(axis=(1,2))
        reaction = -np.einsum('fij,fj->i',Q,local)
        records.append((R,tip,obj,raw,code,local,F,f,reaction))
    pack('rotation.npz',records,'R tip obj raw code local F f reaction'.split())
    R,tip,obj,raw,code,local,F,f,reaction = [np.stack(a) for a in zip(*records)]
    palm = np.zeros((48,7));palm[:,3]=1
    for j in range(48,481,48):
        sl = slice(j-47,j+1)
        truth = f[sl].mean(axis=0)
        projection = reaction[sl].mean(axis=0)
        naive = -R[j]@local[sl].mean(axis=0).sum(axis=0)
        old = block(raw[sl],tip[sl],palm)[:3]
        rate = np.linalg.norm(local[j,:,:2]-local[j-48,:,:2],axis=-1)*40
        rows.append(dict(t_ms=j*1000*DT,normal_up=-R[j,2,2],reaction_up_N=truth[2],
                    shear_rate_N_s=maxabs(rate),world_err_N=float(np.linalg.norm(projection-truth)),
                    last_only_err_N=float(np.linalg.norm(naive-truth)),
                    V15_float32_err_N=float(np.linalg.norm(old-truth))))
    save_csv('rotation.csv',rows)
    peak = {k:max(r[k] for r in rows) for k in list(rows[0])[3:]}
    e = maxabs(local-target)
    return dict(substeps=480,windows=len(rows),local_err_N=e,worst=peak,
             passed=e<1e-9 and peak['world_err_N']<1e-9 and peak['shear_rate_N_s']<1e-9)
if __name__ == '__main__':
    report('bench.json',dict(static=static(),points=points(),rotation=rotation()))
