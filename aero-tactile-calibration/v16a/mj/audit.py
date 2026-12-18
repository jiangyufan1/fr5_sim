"""Recalculate calibration metrics from recorded arrays. No simulator calls."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'source/FR5_Aero'
sys.path.insert(0,str(SRC))
from tendon import Transmission

tr=Transmission()
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def get(file,n):
    with np.load(file,allow_pickle=False) as archive:
        x=dict(archive)
    assert all(np.isfinite(z).all() for z in x.values()),file
    assert x['taxel'].shape==(n,5,10,6,3)
    assert x['cmd'].shape==(n,7)
    assert x['normal'].shape==(n,4,5)
    assert x['normal'].min()>=0
    assert x['state'].shape==(n,4,45)
    assert x['post'].shape==(n,4,16)
    assert x['checks'].shape==(n,4,7)
    assert x['wrench'].shape==(n,4,6,6)
    # Rebuild each object's local Z in world coordinates and check momentum balance.
    obj=x['state'][:,:,16:23].reshape(-1,7)
    R=Rotation.from_quat(obj[:,[4,5,6,3]])
    axis=R.apply([0.,0.,1.])
    assert np.abs(axis[:,0]).min()>.5
    axis[axis[:,0]<0]*=-1
    fw=x['wrench'][:,:,:,:3].reshape(-1,6,3)
    np.testing.assert_allclose(fw.sum(1),0.,atol=1e-9)
    projection=np.einsum('tij,tj->ti',-fw[:,:5],axis)
    G=np.minimum(projection[:,:4].sum(1),-projection[:,4]).clip(min=0)
    np.testing.assert_allclose(G,x['G'].reshape(-1),rtol=0,atol=1.e-12)
    x['P']=x['normal'].sum(2)
    x['digit']=x['taxel'][...,2].clip(min=0).sum((2,3))
    x['Ft']=x['taxel'][...,:2].sum((2,3))
    x['peak']=np.linalg.norm(fw[:,:5],axis=-1).max()
    for i in [0,n-1]:
        np.testing.assert_array_equal(tr.evaluate(x['state'][i,3,:16])[0][[0,4,8,12,16,17]],x['tendon'][i])
    # Continuity across all internal substeps, each post from preceding step.
    np.testing.assert_array_equal(x['post'].reshape(-1,16)[:-1,:7],obj[1:])
    return x

def validity(x):
    depth,active,tilt,dist,ang,rise,btm=x['checks'].reshape(-1,7).T
    valid=(depth.max()<=3 and active.min()==1 and tilt.max()<=15 and dist.max()<5 and ang.max()<12
           and rise.min()>=35 and btm.min()>0 and x['post'][:,:,13].max()<=.001
           and not x['post'][:,:,14:].any() and x['peak']<=8)
    return dict(valid=bool(valid),five=bool(x['digit'].min()>=.05),
                contact_min_N=x['digit'].min(),contact_min_sub_N=x['min_sub'].min(),
                interface_min_N=x['normal'].min(),peak_N=x['peak'],
                five_fraction=np.mean(np.all(x['digit']>=.05,axis=1)),
                shift_max_mm=dist.max(),angle_max_deg=ang.max(),depth_max_mm=depth.max())

def peak(x):
    return np.max(np.abs(x))

def replay(a,b,kind):
    result=dict(test=kind,exact=all(np.array_equal(a[k],b[k]) for k in a),
        max_command_SI=peak(a['cmd']-b['cmd']),max_state_SI=peak(a['state']-b['state']),
        max_xyz_mm=1000*np.linalg.norm(a['post'][:,:,:3]-b['post'][:,:,:3],axis=2).max(),
        max_G_N=peak(a['G']-b['G']),max_P_N=peak(a['P']-b['P']),
        max_shear_N=np.linalg.norm(a['Ft']-b['Ft'],axis=-1).max(),
        max_taxel_N=peak(a['taxel']-b['taxel']),max_digit_N=peak(a['digit']-b['digit']),
        dG_end_N=(b['G'][-48:]-a['G'][-48:]).mean(),
        dP_end_N=(b['P'][-48:]-a['P'][-48:]).mean(),
        max_digit_interface_N=peak(a['normal']-b['normal']))
    return result

def stats(b,a,z):
    # b=100 ms before. a=action. z=uninterrupted zero increment.
    v=float(a['value'])
    mask=[0,1,2,3,5,6]
    cmd0=b['cmd'][-1]
    assert np.all(a['cmd'][:,4]==cmd0[4])
    assert np.all(a['cmd'][12:]==a['cmd'][11])
    assert np.all(a['cmd']>=tr.limits[:,0]) and np.all(a['cmd']<=tr.limits[:,1])
    actual=(cmd0[mask]-a['cmd'][11,mask])*1e6
    requested=v*np.array([50,50,50,50,40,40])
    clipped=peak(actual-requested)>1.e-8
    q=a['state'][[0,12],0,:16]
    move=(tr.evaluate(q[0])[0]-tr.evaluate(q[1])[0])[[0,4,8,12,16,17]]*1.e6
    now=a['tendon'][-48:].mean(0)
    shear=np.diff(np.concatenate((b['Ft'][-1:],a['Ft'])),axis=0)*480
    # Force is computed on the pre-step pose. t=25 ms is [12,0].
    signed=np.sign(v)*(a['G']-z['G']).reshape(-1)
    fails=np.flatnonzero(signed<=.01)
    first_pass=(int(fails[-1])+1) if len(fails) else 0
    t010=first_pass/1.92 if first_pass<len(signed) else None
    returns=dict(value=v,settled_010_ms=t010,dc_um=actual.mean(),clipped=clipped,
        abduction_target_rad=a['cmd'][11,4]-cmd0[4],measured_abduction_rad=q[1,12]-q[0,12],
        tendon_25ms_um=move.mean(),tendon_end_um=1e6*(b['tendon'].mean(0)-now).mean(),
        tendon_net_um=1e6*(z['tendon'][-48:].mean(0)-now).mean(),
        G_pre_N=b['G'].mean(),G_end_N=a['G'][-48:].mean(),P_pre_N=b['P'].mean(),P_end_N=a['P'][-48:].mean(),
        dG_pre_N=a['G'][-48:].mean()-b['G'].mean(),dG_net_N=(a['G'][-48:]-z['G'][-48:]).mean(),
        dG_25ms_N=a['G'][12,0]-z['G'][12,0],dP_25ms_N=a['P'][12,0]-z['P'][12,0],
        dP_net_N=(a['P'][-48:]-z['P'][-48:]).mean(),Fz_end_N=a['wrench'][-48:,:,5,2].mean(),
        Smax_peak_Ns=np.linalg.norm(shear,axis=2).max(),
        **validity(a),**{f'dc{i}_um':x for i,x in enumerate(actual)},
        **{f'move{i}_um':x for i,x in enumerate(move)},
        **{f'min_{name}_N':x for name,x in zip(['index','middle','ring','pinky','thumb'],a['digit'].min(0))})
    return returns

def write_csv(file,rows):
    with file.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def main(pilot=False):
    root=HERE/('pilot' if pilot else 'raw')
    meta=json.loads((root/'manifest.json').read_text())
    assert all(sha(HERE.parents[1]/f)==digest for f,digest in meta['files'].items())
    assert not meta['train'] and meta['frames']==264 and meta['prefix']==1440
    assert meta['ids']==([1] if pilot else [x+y for x in (0,20,40,60) for y in (1,2,3,4)])
    actions=[];tests=[];pairs=[]
    for i in meta['ids']:
        d=root/f'{i:02}'
        st=json.loads((d/'status.json').read_text())
        assert st['id']==i and st['history_nonzero']>0 and st['old_joint_pose_maxdiff']==0
        assert st['reset_state_equal'] and st['reset_hi25_state_equal']
        assert st['reset_prefix_equal'] and st['reset_hi25_prefix_equal']
        keys={k:st[k] for k in ['id','kind','mass_g','mu']}
        before=get(d/'before.npz',48)
        with np.load(d/'snapshot.npz',allow_pickle=False) as snap:
            assert snap['tick']==5760 and snap['frame']==1440
            assert np.count_nonzero(snap['history'])==st['history_nonzero']
            np.testing.assert_array_equal(before['cmd'][-1],snap['cmd'])
        zz=get(d/'continuous.npz',264)
        plus=get(d/'hi25.npz',264)
        keep={}
        for name in ['restored','reset','reset_hi25','nohist']:
            a=plus if name=='reset_hi25' else zz
            b=get(d/f'{name}.npz',264)
            tests.append(dict(**keys,**replay(a,b,name)))
        valid_replays=tests[-4:-1]
        re=max(row['max_G_N'] for row in valid_replays)
        repeatable=(re<=.005 and all(row['exact'] for row in valid_replays))
        for name in ['continuous','lo25','hi25','lo50','hi50']:
            a=zz if name=='continuous' else (plus if name=='hi25' else get(d/f'{name}.npz',264))
            np.testing.assert_array_equal(before['post'][-1,-1,:7],a['state'][0,0,16:23])
            item=dict(**keys,name=name,**stats(before,a,zz))
            actions.append(item)
            keep[name]=item
        z=keep['continuous']
        for speed in [25,50]:
            u=keep[f'hi{speed}']
            l=keep[f'lo{speed}']
            active=[u,l]
            physical=all(row['valid'] and row['five'] for row in [validity(before),z,u,l])
            motion=all(np.sign(row['value'])*row[k]>0 for row in active
                       for k in ['dc_um','tendon_25ms_um','tendon_end_um','tendon_net_um'])
            gap=min(-l['dG_net_N'],u['dG_net_N'])
            pre=min(-l['dG_pre_N'],u['dG_pre_N'])
            ok=physical and repeatable and motion
            pairs.append(dict(**keys,speed=speed/100,repeatable=repeatable,physical=physical,motion=motion,
                G_lo_N=l['G_end_N'],G_zero_N=z['G_end_N'],G_hi_N=u['G_end_N'],
                P_lo_N=l['P_end_N'],P_zero_N=z['P_end_N'],P_hi_N=u['P_end_N'],
                gap_min_N=gap,change_pre_min_N=pre,error_max_N=re,
                net_only_010=(gap>max(.01,3*re)),
                fast_010=(min(-l['dG_25ms_N'],u['dG_25ms_N'])>max(.01,3*re)),
                **{f'pass_{mg:03}':bool(ok and min(gap,pre)>max(mg/1000,3*re)) for mg in [5,10,20]}))
    dst=HERE/('pilot_audit' if pilot else 'audit')
    dst.mkdir(exist_ok=True)
    for label,rows in [('actions',actions),('replay',tests),('pairs',pairs)]:
        write_csv(dst/f'{label}.csv',rows)
    summary=[]
    for kind in ['all',*sorted({p['kind'] for p in pairs})]:
        for speed in [.25,.50]:
            rows=[p for p in pairs if p['speed']==speed and kind in (p['kind'],'all')]
            out=dict(kind=kind,speed=speed,n=len(rows))
            for k in ['repeatable','physical','motion','fast_010','net_only_010','pass_005','pass_010','pass_020']:
                out[k]=sum(int(p[k]) for p in rows)
            for k in ['G_lo_N','G_zero_N','G_hi_N','P_lo_N','P_zero_N','P_hi_N']:
                out[k]=np.mean([p[k] for p in rows])
            out['gap_min_N']=min(p['gap_min_N'] for p in rows)
            summary.append(out)
    write_csv(dst/'summary.csv',summary)
    manifest={str(f.relative_to(HERE)):sha(f) for f in sorted(root.glob('**/*')) if f.is_file()}
    (dst/'hashes.json').write_text(json.dumps(manifest,indent=2))
    print(summary[:2])
    print('Files verified and hashed',len(manifest))
    print('Restored/reset/positive exact',sum(t['exact'] for t in tests if t['test']!='nohist'))
    for key in ['max_G_N','max_P_N','max_shear_N','max_xyz_mm','dG_end_N']:
        vals=[abs(t[key]) for t in tests if t['test']=='nohist']
        print('No memory',key,'min median max',min(vals),np.median(vals),max(vals))

if __name__=='__main__':
    main('pilot' in sys.argv)
