"""V16-A deterministic side-grasp calibration. Calls archived MuJoCo only."""
import ctypes as C
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,json,os
import numpy as np

HERE=Path(__file__).resolve().parent
STAGE=HERE.parents[1]/'source/articulated'
sys.path.insert(0,str(STAGE))
import runner as r

API=r.L
ptr=r.ptr
assert API.mj_version()==337
# See dynamics.cpp Stage, mujoco 3.3.7 mjdata.h mjSTATE_INTEGRATION
class Stage(C.Structure):
    _fields_=[('m',C.c_void_p),('d',C.c_void_p)]

ALL=(1<<13)-1
API.mj_stateSize.argtypes=[C.c_void_p,C.c_uint]
API.mj_stateSize.restype=C.c_int
for fn in (API.mj_getState,API.mj_setState):
    fn.argtypes=[C.c_void_p]*3+[C.c_uint]
    fn.restype=None

IDS=[x+y for x in (0,20,40,60) for y in (1,2,3,4)]
FILES={row['id']:row['sha256'] for row in csv.DictReader((STAGE/'full/results.csv').open())}
DT=1/1920
K0=1440
N=264
MAIN_ACTIONS=dict(restored=0.,lo25=-.25,hi25=.25,lo50=-.50,hi50=.50,nohist=0.)

class Scene:
    def __init__(self,i):
        source=r.roster[i-1].copy()
        a=self.a=source.pop('pulses')[0][0]
        self.c=r.Case(**source)
        self.palm,_,self.obj=r.make_pose(i,4)
        file=STAGE/f'full/{i:02}_orig.npz'
        assert r.sha(file)==FILES[file.stem]
        with np.load(file,allow_pickle=False) as data:
            self.q=data['initial_q']
            self.v=data['initial_v']
            self.old=data['states'][:a].copy()
        assert len(self.old)==a and a<K0-48 and self.old.shape[1]==37
        self.targets=np.vstack([self.old[:,:7],np.tile(self.old[-1,:7],(K0-a,1))])
        assert np.all(self.palm[a*4:]==self.palm[a*4])
        kind=self.c.kind
        self.verts=r.sidewall()[0] if kind=='cup' else r.mesh(kind,*r.SIZES[kind])[0]

class Sim:
    def __init__(self,scene):
        self.s=scene
        c=scene.c
        self.handle=r.open_model(c,DT)
        self.st=Stage.from_address(self.handle)
        self.layer=r.FastFoundation([r.ConvexPadContact(scene.verts)],
                 r.Material(5e7,2e7,1.4e4,3500,c.static_mu,c.dynamic_mu))
        API.initial(self.handle,ptr(scene.q),ptr(scene.v),ptr(scene.obj))
        self.last=None
        self.k=0
        self.old_err=0.

    def close(self):
        API.closestage(self.handle)

    def snapshot(self):
        state=np.zeros(API.mj_stateSize(self.st.m,ALL))
        API.mj_getState(self.st.m,self.st.d,ptr(state),ALL)
        return dict(integration=state,history=self.layer._history.copy(),
                    tick=self.layer._tick,last=self.last.copy(),cmd=self.cmd.copy(),
                    anchor=self.anchor.copy(),axis0=self.axis0.copy(),frame=self.k)

    def restore(self,snapshot,drop=False):
        z=snapshot
        API.mj_setState(self.st.m,self.st.d,ptr(z['integration']),ALL)
        self.layer._tick=int(z['tick'])
        if not drop:self.layer._history[:]=z['history']
        self.cmd=z['cmd'].copy()
        self.last=z['last'].copy()
        self.k=int(z['frame'])
        self.axis0=z['axis0'].copy()
        self.anchor=z['anchor'].copy()
        assert self.k==K0 and self.k*4==self.layer._tick
        assert self.last.shape==(6,7)

    def trace(self,commands,keep):
        c=self.s.c
        u=np.empty(45);tip=np.zeros((5,13));obj=np.zeros(13);com=np.empty((5,3))
        t=np.empty((5,7));w=np.empty((6,6));post=np.empty(16)
        data=dict(cmd=commands[-keep:],taxel=np.zeros((keep,5,10,6,3)),
                  state=np.zeros((keep,4,45)),normal=np.zeros((keep,4,5)),
                  wrench=np.zeros((keep,4,6,6)),post=np.zeros((keep,4,16)),
                  checks=np.zeros((keep,4,7)),G=np.zeros((keep,4)),
                  tendon=np.zeros((keep,6)),min_sub=np.zeros((keep,4,5)))
        for z,cmd in enumerate(commands):
            k=self.k
            b=z+keep-len(commands)
            self.cmd=cmd
            for j in range(4):
                y=self.s.palm[k*4+j]
                API.position(self.handle,ptr(y),ptr(u),ptr(t),ptr(com))
                tip[:,:7]=t;obj[:7]=u[16:23]
                current=np.vstack((t,obj[:7]))
                if self.last is not None:
                    v=(current[:,:3]-self.last[:,:3])/DT
                    om=(r.rot(current)*r.rot(self.last).inv()).as_rotvec()/DT
                    tip[:,7:10]=v[:5];tip[:,10:]=om[:5];obj[7:10]=v[5];obj[10:]=om[5]
                self.last=current
                valid=c.kind!='cup' or r.eligible(tip,obj,r.RADIUS)
                law,depth,F,M,f,tau=self.layer.step(tip,obj,com,obj[:3],DT)
                w[:5,:3]=F;w[:5,3:]=M;w[5,:3]=f;w[5,3:]=tau
                torque=r.tr.torque(u[:16],u[23:39],cmd)
                warning=API.advance(self.handle,ptr(torque),ptr(w),ptr(post))
                if warning:raise RuntimeError(('MuJoCo',warning))
                if k==599 and j==3:
                    self.anchor=r.rot(y).inv().apply(post[:3]-y[:3])
                    self.axis0=r.rot(y).inv().apply(r.rot(post).as_matrix()[:,0])
                if b>=0:
                    data['taxel'][b]+=law/4.
                    data['min_sub'][b,j]=law[...,2].clip(min=0).sum((1,2))
                    data['state'][b,j]=u
                    data['normal'][b,j]=self.layer.interface_normal_N
                    data['wrench'][b,j]=w
                    data['post'][b,j]=post
                    axis=r.rot(obj).as_matrix()[:,2]
                    side=-F@(axis*np.sign(axis[0]))
                    data['G'][b,j]=max(0.,min(side[:4].sum(),-side[4]))
                    R=r.rot(post).as_matrix()
                    rel=r.rot(y).inv().apply(post[:3]-y[:3])
                    tilt=np.degrees(np.arccos(np.clip(-R[2,0],-1.,1.)))
                    dx=1000*np.linalg.norm(rel-self.anchor)
                    angle=np.degrees(np.arccos(np.clip(self.axis0@r.rot(y).inv().apply(R[:,0]),-1.,1.)))
                    rise=1000*(post[2]-self.s.obj[2])
                    bottom=1000*(post[2]+(self.s.verts@R[2]).min())
                    data['checks'][b,j]=[depth*1000,valid,tilt,dx,angle,rise,bottom]
                    if j==3:data['tendon'][b]=r.tr.evaluate(u[:16])[0][[0,4,8,12,16,17]]
            if k<self.s.a:
                self.old_err=max(self.old_err,np.abs(np.r_[u[:16],y,post[:7]]-self.s.old[k,7:]).max())
            self.k+=1
        return data

    def branch(self,value):
        request=value*np.array([1.,1.,1.,1.,0.,1.,1.])
        target=r.control.increment(self.cmd,request,r.goal,r.tr.limits)
        cmd=np.vstack([target,np.tile(target[-1],(N-12,1))])
        return dict(value=value,**self.trace(cmd,N))

def save(folder,name,record):
    if not all(np.isfinite(x).all() for x in record.values()):
        raise RuntimeError(('nonfinite',folder,name))
    with (folder/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,**record)

def job(job_spec):
    root,i=job_spec
    folder=root/f'{i:02}'
    folder.mkdir()
    s=Scene(i)
    sim=Sim(s)
    prefix=sim.trace(s.targets,48)
    z=sim.snapshot()
    stats=dict(id=i,kind=s.c.kind,mass_g=s.c.mass_g,mu=s.c.dynamic_mu,
        freeze=s.a,history_nonzero=int(np.count_nonzero(z['history'])),
        old_joint_pose_maxdiff=sim.old_err)
    save(folder,'before',prefix)
    save(folder,'snapshot',z)
    save(folder,'continuous',sim.branch(0.))
    sim.close()
    with np.load(folder/'snapshot.npz',allow_pickle=False) as archive:
        snap=dict(archive)
    for name,value in MAIN_ACTIONS.items():
        sim=Sim(s)
        sim.restore(snap,drop=name=='nohist')
        save(folder,name,sim.branch(value))
        sim.close()
    for name,value in [('reset',0.),('reset_hi25',.25)]:
        sim=Sim(s)
        fresh=sim.trace(s.targets,48)
        new=sim.snapshot()
        stats[name+'_state_equal']=all(np.array_equal(v,new[key]) for key,v in z.items())
        stats[name+'_prefix_equal']=all(np.array_equal(v,fresh[key]) for key,v in prefix.items())
        save(folder,name,sim.branch(value))
        sim.close()
    (folder/'status.json').write_text(json.dumps(stats,indent=2))
    return stats

if __name__=='__main__':
    folder=HERE/('raw' if len(sys.argv)==1 else 'pilot')
    folder.mkdir()
    ids=IDS if len(sys.argv)==1 else [1]
    files=[Path(__file__),HERE/'run.sh',HERE/'PROTOCOL.md',STAGE/'libstage.so',STAGE/'runner.py',
           STAGE/'dynamics.cpp',STAGE/'full/results.csv',*STAGE.glob('*.xml'),r.S/'schedule.json',
           r.S/'libsurface_foundation.so',*r.S.glob('*.py'),r.S.parent/'tendon.py',
           r.S.parent/'routing.npz',r.S.parent/'trial.json']
    metadata=dict(version=API.mj_version(),ids=ids,prefix=K0,frames=N,dt=DT,
                  train=False,python=sys.version.split()[0],files={str(f.relative_to(HERE.parents[1])):r.sha(f) for f in files},
                  trials={f'{i:02}':FILES[f'{i:02}_orig'] for i in ids})
    (folder/'manifest.json').write_text(json.dumps(metadata,indent=2))
    with ProcessPoolExecutor(max_workers=min(3,len(ids))) as pool:
        for x in pool.map(job,[(folder,i) for i in ids]):
            print(x,flush=True)
