"""Same archived kinematics, distinct restorations of the C++ pad model."""
from common import *
from upright import SIZES
from upright_shapes import mesh
from shell_query import sidewall

import os
ARCHIVE = Path(os.environ.get('V15_TRAIN', HERE/'v15_train')).resolve()
LENGTH = 96
OUT = HERE/'replay'
OUT.mkdir(exist_ok=True)

def advance(sensor, pose, com):
    raw, depth, F, M, f, m = sensor.step(pose[:5],pose[5],com[:5],com[5],DT)
    wrench = np.vstack([np.column_stack([F,M]), np.r_[f,m]])
    diag = np.r_[depth, sensor.active_sites, sensor.sliding_sites, sensor.normal_changes,
                 sensor.interface_normal_N, sensor.negative_z_N, sensor.max_normal_depth_m]
    return raw, wrench, diag

def endhash(sensor):
    return sha(sensor._history.tobytes()+np.int64(sensor._tick).tobytes())

def compare(kind, label, k, make, x, com, baseline, end):
    name = f'{kind}_{label}_{k}'
    arrays = dict(pose=x[k:k+LENGTH],com=com[k:k+LENGTH])
    raw, w, diag = [np.stack(v) for v in zip(*baseline[k:k+LENGTH])]
    arrays.update(raw=raw,wrench=w,diag=diag)
    rows = []
    for mode in ('full','clear_history','clear_tick'):
        sim = make()
        with np.load(OUT/(name+'_state.npz')) as state:
            if mode != 'clear_history':
                sim._history[:] = state['history']
            if mode != 'clear_tick':
                sim._tick = int(state['tick'])
        a, b, d = [np.stack(v) for v in zip(*(advance(sim,x[j],com[j]) for j in range(k,k+LENGTH)))]
        arrays[mode+'_raw'], arrays[mode+'_wrench'], arrays[mode+'_diag'] = a,b,d
        shear = np.linalg.norm((a-raw)[...,:2].sum(axis=(2,3)),axis=-1)
        rows.append(dict(kind=kind,phase=label,k=k,mode=mode,active_first=int(diag[0,1]),
                    slip_first=int(diag[0,2]),slip_max=int(diag[:,2].max()),
                    max_taxel_N=maxabs(a-raw), max_shear_per_pad_N=maxabs(shear),
                    last_shear_per_pad_N=maxabs(shear[-1]),
                    force_component_N=maxabs((b-w)[...,:3]),moment_component_Nm=maxabs((b-w)[...,3:]),
                    diag_equal=np.array_equal(d,diag),end_hash=endhash(sim),reference_hash=end,
                    all_equal=np.array_equal(a,raw) and np.array_equal(b,w) and np.array_equal(d,diag)
                    and endhash(sim)==end))
    np.savez_compressed(OUT/(name+'_windows.npz'),**arrays)
    return rows

def run(r):
    kind = r['kind']
    path = ARCHIVE/f"{r['index']:02}_{kind}.npz"
    digest = sha(path.read_bytes())
    assert digest == r['sha256']
    z = np.load(path)
    assert int(z['substeps'])==4
    mu = Material(kn=5e7*float(z['k_scale']),kt=2e7*float(z['k_scale']),
                  cn=1.4e4*float(z['c_scale']),ct=3500*float(z['c_scale']),
                  static=r['static_mu'],dynamic=r['dynamic_mu'])
    models = [ConvexPadContact(v) for v in (sidewall() if kind=='cup' else [mesh(kind,*SIZES[kind])[0]])]
    def make():
        return FastFoundation(models,mu)
    p = np.concatenate([z['tip'],z['object_pre'][:,None]],axis=1)
    com = z['com']
    x = np.zeros((*p.shape[:2],13))
    x[:,:,:7] = p
    x[1:,:,7:10] = np.diff(p[:,:,:3],axis=0)/DT
    q = Rot.from_quat(p[:,:,[4,5,6,3]].reshape(-1,4))
    x[1:,:,10:] = (q[6:]*q[:-6].inv()).as_rotvec().reshape(-1,6,3)/DT
    assert z['active_sites'][0] == 0
    windows = {'pre':4320,'event1':4*(r['event_plan'][0][0]+24),
               'event2':4*(r['event_plan'][1][0]+24),
               'maxslide':4321+int(np.argmax(z['sliding_sites'][4320:-LENGTH]))}
    sim, trace, ends = make(), [], {}
    for k, state in enumerate(x):
        for label, j in windows.items():
            if k == j:
                np.savez_compressed(OUT/f'{kind}_{label}_{j}_state.npz',history=sim._history,
                                    tick=sim._tick,previous=x[k-1],material=sim._material)
        trace.append(advance(sim,state,com[k]))
        if k+1-LENGTH in windows.values():
            ends[k+1-LENGTH] = endhash(sim)
    raw, w, diag = [np.stack(v) for v in zip(*trace)]
    old = np.column_stack([z[q] for q in ['depth','active_sites','sliding_sites','normal_changes',
                                           'interface_normal_N','negative_projection_N','interface_depth_m']])
    ref = dict(kind=kind,path=path.name,sha256=digest,n=len(trace),
               raw32_N=maxabs(raw.astype('f4')-z['raw']), force_N=maxabs((w-z['wrench'])[...,:3]),
               moment_Nm=maxabs((w-z['wrench'])[...,3:]),diag_equal=np.array_equal(diag,old),
               slide_steps=int((diag[:,2]>0).sum()),stick_only_steps=int(((diag[:,2]==0)&(diag[:,1]>0)).sum()))
    print(ref,flush=True)
    z.close()
    rows = [row for label,k in windows.items() for row in compare(kind,label,k,make,x,com,trace,ends[k])]
    return rows,ref

if __name__=='__main__':
    rows, refs = [], []
    for line in (ARCHIVE/'results.jsonl').read_text().splitlines()[:4]:
        cases, ref = run(json.loads(line))
        refs.append(ref)
        rows.extend(cases)
        save_csv('replay.csv',rows)
        save_csv('archives.csv',refs)
    summary = dict(reference_steps=sum(r['n'] for r in refs),
                   archival_match=all(r['raw32_N']==r['force_N']==r['moment_Nm']==0 and r['diag_equal'] for r in refs))
    for mode in ['full','clear_history','clear_tick']:
        cond = [r for r in rows if r['mode']==mode]
        peaks = [r['max_shear_per_pad_N'] for r in cond]
        summary[mode] = dict(n=len(cond),identical=sum(r['all_equal'] for r in cond),
            min_peak_N=min(peaks), median_peak_N=float(np.median(peaks)),max_peak_N=max(peaks),
            min_end_N=min(r['last_shear_per_pad_N'] for r in cond),max_end_N=max(r['last_shear_per_pad_N'] for r in cond))
    report('replay.json',summary)
