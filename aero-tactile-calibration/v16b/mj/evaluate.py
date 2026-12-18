"""Frozen V16-B lower policy only. 16 fixed-wrist paired scenes, no training."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, os, json, hashlib, time
import numpy as np

HERE=Path(__file__).resolve().parent
B=HERE.parent
A=B.parent/'v16a'/'mj'
sys.path.insert(0,str(A))
import calibrate as cal
from calibrate import r
sys.path[:0]=[str(B/'lower'),str(B.parent/'source/FR5_Aero/rl')]
SCHEDULE={
    'hold':[], 'lo25':[-.25], 'hi25':[.25], 'lo50':[-.50], 'hi50':[.50],
    'mp':[-.50,.50], 'pm':[.50,-.50], 'lo3':[-.25]*3,'mix':[-.25]*3+[0.]*5+[.25]*3,'repeat':[.25]
}
COUNT=22
MODEL=B/'ckpt/selected.pt'
def schedule(tag):
    u=SCHEDULE[tag]
    return np.array(u+[0.]*(COUNT-len(u)))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def policy():
    import torch
    torch.set_num_threads(1)
    from net import Policy
    return Policy(MODEL)
class Sanity:
    """Fixed probes for plumbing only. Not a V16-B result."""
    def reset(self):pass
    def step(self,taxel,tip,cmd,goal,u):
        return u*np.array([1.,1.,1.,1.,0.,1.,1.])
def run_one(sim,snap,before,tag,actor):
    sim.restore(snap)
    actor.reset()
    np.testing.assert_array_equal(sim.cmd,before['cmd'][-1])
    tr=before
    traces=[];acts=[];last=[];raw=[]
    for j,u in enumerate(schedule(tag)):
        assert sim.k==1440+12*j and sim.layer._tick==4*sim.k
        tip=sim.last[:5].copy()
        taxel=tr['taxel'][-12:].mean(0).astype(np.float32)
        cmd=sim.cmd.copy()
        action=np.asarray(actor.step(taxel.copy(),tip.copy(),cmd.copy(),r.goal.copy(),float(u)),dtype=float)
        assert action.shape==(7,) and np.isfinite(action).all()
        acts.append(action.copy())
        raw.append(getattr(actor,"last_raw",action).copy())
        last.append(tip)
        targets=r.control.increment(cmd,action,r.goal,r.tr.limits)
        tr=sim.trace(targets,12)
        traces.append(tr)
    assert sim.k==1440+264 and sim.layer._tick==sim.k*4
    out={key:np.concatenate([s[key] for s in traces]) for key in tr}
    out.update(request=schedule(tag),action=np.asarray(acts),tip=np.asarray(last),preclip=np.asarray(raw))
    return out
def worker(spec):
    i,sanity,model_id=spec
    t=time.monotonic()
    dest=HERE/('sanity' if sanity else 'raw')/f'{i:02}'
    dest.mkdir()
    src=A/f'raw/{i:02}'
    stat=json.loads((src/'status.json').read_text())
    snap=load(src/'snapshot.npz')
    before=load(src/'before.npz')
    scene=cal.Scene(i)
    assert stat['id']==i and stat['kind']==scene.c.kind and snap['tick']==5760
    actor=Sanity() if sanity else policy()
    if not sanity:assert sha(MODEL)==model_id
    for tag in SCHEDULE:
        sim=cal.Sim(scene)
        try:result=run_one(sim,snap,before,tag,actor)
        finally:sim.close()
        if sanity and tag in ['lo25','hi25','lo50','hi50','hold','repeat']:
            base=load(src/({'hold':'continuous','repeat':'hi25'}.get(tag,tag)+'.npz'))
            for k in base:
                if k!='value':np.testing.assert_array_equal(result[k],base[k])
        with (dest/f'{tag}.tmp').open('wb') as f:np.savez_compressed(f,**result)
        (dest/f'{tag}.tmp').replace(dest/f'{tag}.npz')
    return i,stat['kind'],round(time.monotonic()-t,2)
def inputs(ids,sanity):
    parent=json.loads((A/'raw/manifest.json').read_text())
    hs=json.loads((A/'audit/hashes.json').read_text())
    assert parent['ids']==cal.IDS and parent['version']==cal.API.mj_version()==337
    assert all(sha(B.parent/k)==v for k,v in parent['files'].items())
    for id in ids:
        for tag in ['before.npz','snapshot.npz','continuous.npz','status.json']:
            p=f'raw/{id:02}/{tag}'
            assert sha(A/p)==hs[p]
    for name in ['control.py','foundation_world.py','libsurface_foundation.so','surface_foundation.py']:
        assert sha(r.S/name)==sha(B.parent/'source/FR5_Aero/rl'/name)
    paths=[A/'raw/manifest.json',A/'audit/hashes.json',A/'audit.py',A/'calibrate.py',
           HERE/'PROTOCOL.md',HERE/'run.sh',HERE/'evaluate.py']
    if not sanity:paths+=[B/'lower/net.py',MODEL]
    return {str(k.relative_to(B.parent)):sha(k) for k in paths}
def main(sanity=False):
    ids=[1] if sanity else cal.IDS
    files=inputs(ids,sanity)
    root=HERE/('sanity' if sanity else 'raw')
    root.mkdir()
    model_id=files.get(str(MODEL.relative_to(B.parent)))
    meta=dict(sanity=sanity,training=False,upper=False,selected=model_id,
              python=sys.version.split()[0],ids=ids,files=files,schedule=SCHEDULE,blocks=COUNT)
    (root/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('BEGIN',time.ctime(), model_id)
    with ProcessPoolExecutor(max_workers=min(len(ids),4)) as pool:
        for row in pool.map(worker,[(i,sanity,model_id) for i in ids]):print(time.ctime(),row)
    print('END',time.ctime())
if __name__=='__main__':
    assert sys.argv[1:] in [[],['--sanity']]
    main('--sanity' in sys.argv)
