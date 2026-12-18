"""V16-A. Offline audit of independent open-loop recordings. No policy or simulator."""
from pathlib import Path
import sys, csv, json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation as Rot
O=Path(__file__).resolve().parent
A=O.parent
D=A/'isaac/raw'
sys.path.insert(0,str(A.parent/'source/FR5_Aero/rl'))
from foundation_world import BASIS
from control import SPEED,SIGN,HI,LO,CABLE,increment
K=1248
N=K+264
L=4*K
B=48
H=12
modes=['ref','repeat','restore','m25','p25','m50','p50','mp','pm']
def table(name,rows):
    if not rows:return
    with (O/f'{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
def peak(x):return np.abs(x).max()
def dist(x):return np.linalg.norm(x,axis=-1).max()
def mat(x):
    return Rot.from_quat(x[..., [4,5,6,3]].reshape(-1,4)).as_matrix().reshape(x.shape[:-1]+(3,3))
def avg(x):return x.reshape((-1,4)+x.shape[1:]).mean(1)
def block(x):return x.reshape((-1,48)+x.shape[1:]).mean(1)
def dot(R,f):return np.einsum('...ij,...j->...i',R,f)
def fingerprint(*arrays):
    h=hashlib.sha256()
    for x in arrays:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def window(x):return x[-B:].mean()
def inspect(i,tag):
    p=D/f'{i:02}_{tag}.npz'
    state=D/f'{i:02}_{"ref" if tag=="restore" else tag}_state.npz'
    with np.load(state) as s:
        st=fingerprint(*(s[k] for k in sorted(s.files) if not k.startswith('rng_')))
        rng=fingerprint(*(s[k] for k in sorted(s.files) if k.startswith('rng_')))
        # Reset simulates 48 approach ticks before frame zero. The contact clock includes them.
        assert s['tick']==L+192 and s['micro_tick']==L+191 and s['phase']==K
        hist=fingerprint(s['history'],s['tick'])
    with np.load(p) as z:
        keys='raw tip physical mass_trace_g mass_target_g wrench object_pre object_post palm_post commands length_m joint_q taxels action delta goal interface_normal_N monitor gravity com in_domain limits'.split()
        x={k:z[k] for k in keys}
        reason=str(z['reason'])
        meta=dict(i=i,shape=str(z['kind']),g=float(x['mass_target_g'][0]),mode=tag)
        gate=int(z['gate_tick'])
        assert z['K']==K and z['N']==N and z['duplicate_contacts']==0 and z['substeps']==4 and z['tag']==tag
        assert all(np.isfinite(v).all() for v in x.values())
    raw=x['raw']; w=x['wrench']; tip=x['tip']; phys=x['physical']; obj=x['object_pre']
    n=len(phys)
    assert len(raw)==len(tip)==4*n and len(x['action'])*12==n-gate
    assert n==N and not reason,(p,n,reason)
    assert np.allclose(x['mass_trace_g'],meta['g'],rtol=1e-5)
    assert np.allclose(phys[:,0],np.arange(n)/480,rtol=0,atol=1.e-12)
    cmd=x['commands'][:,6:]; act=x['action']
    # Verify the exact seven-command ramps and that the applied command is the declared probe.
    val=dict(ref=0.,repeat=0.,restore=0.,m25=-.25,p25=.25,m50=-.5,p50=.5,mp=-.5,pm=.5)[tag]
    req=np.zeros(((N-K)//12,7));req[0,CABLE]=val
    if tag in ['mp','pm']:req[1]=-req[0]
    assert np.array_equal(act[(K-gate)//12:],req)
    assert peak((cmd[K-1]-x['goal'])[CABLE]*SIGN[CABLE]-SPEED[CABLE]*.075)<1e-10
    ramp=np.vstack([increment(cmd[k-1],r,x['goal'],x['limits']) for k,r in zip(range(gate,n,H),act)])
    assert peak(ramp-cmd[gate:])<1e-12
    prefix=fingerprint(raw[:L],w[:L],tip[:L],obj[:L],x['object_post'][:L],x['com'][:L],x['palm_post'][:L],phys[:K],x['joint_q'][:K],x['commands'][:K],act[:(K-gate)//12])
    # Check the hand's actual transmitted force against independent frame conversion.
    R=mat(tip) @ BASIS.T
    a,b=R[...,0],R[...,2]
    ori=np.concatenate([a,b],axis=-1).reshape(4*n,30)
    recon=np.stack([a,np.cross(b,a),b],-1)
    assert R.shape==(4*n,5,3,3)
    local=raw.sum((2,3),dtype=np.float64)
    world=dot(recon,local)
    shear=local.copy();shear[...,2]=0
    T=dot(R,shear)
    # Current sensor x,z axes are synchronous with the last force sample, not a future sample.
    causal=ori[47::48].astype(np.float32)
    S=np.linalg.norm(np.diff(block(shear),axis=0),axis=-1)*40
    fz=-world.sum(1)[:,2]
    Fz=w[:,5,2]
    Tg=-T.sum(1)[:,2]
    axis=mat(obj)[:,:,2].copy()
    axis*=np.sign(axis[:,0:1])
    F=np.einsum('tij,tj->ti',-w[:,:5,:3],axis)
    G=np.minimum(F[:,:4].sum(1),-F[:,4]).clip(0)
    Ft=np.einsum('tij,tj->ti',-world,axis)
    Graw=np.minimum(Ft[:,:4].sum(1),-Ft[:,4]).clip(0)
    P=x['interface_normal_N'].sum(1)
    assert peak(avg(raw.astype(np.float64))-x['taxels'])<1.e-6
    assert peak(x['taxels'][...,2].clip(0).sum((2,3))-phys[:,14:19])<2.e-6
    frames=dict(**meta,gate=gate,steps=len(raw),poses=len(raw)*5,cycles=len(causal),
       ortho=peak(np.swapaxes(R,-1,-2)@R-np.eye(3)),det=peak(np.linalg.det(R)-1),reconstruct=peak(R-recon),
       pad_N=dist(world-w[:,:5,:3]),reaction_N=dist(world.sum(1)+w[:,5,:3]),fz_N=peak(fz-Fz),G_error_N=peak(Graw-G),
       last_only_N=dist(dot(R[47::48],block(local))-block(world)),G_before_N=G[L-192:L].mean(),
       P_before_N=P[L-192:L].mean(),Fz_before_N=Fz[L-192:L].mean(),Tg_before_N=Tg[L-192:L].mean(),
       support_before_N=phys[K-B:K,3].max(),five_min_N=phys[K-B:,14:19].min(),
       min_gap_mm=phys[K-B:,2].min(),max_drift_mm=x['delta'][K-B:,0].max(),max_angle_deg=x['delta'][K-B:,1].max(),
       external_N=peak(phys[:,8]),mass_err_g=peak(x['mass_trace_g']-meta['g']))
    assert frames['reaction_N']<1.e-5 and frames['pad_N']<1.e-5 and frames['det']<1.e-12
    assert frames['external_N']==0 and frames['support_before_N']<=.001
    if tag=='ref':
        np.savez_compressed(O/f'observations/{i:02}.npz',end_frame=np.arange(H,n+1,H),sensor_xz_world=causal,
             outward_up_cos=-causal.reshape(-1,5,6)[...,5],tangential_local_N=block(shear)[...,:2],
             rate_end_frame=np.arange(2*H,n+1,H),S_N_s=S,gravity_shear_N=block(Tg),support_N=block(fz),G_N=block(G),P_N=block(P))
    ok=(not reason and n==N and frames['min_gap_mm']>2 and phys[K-B:,3].max()<=.001 and
        x['in_domain'][4*(K-B):].all() and frames['max_drift_mm']<5 and frames['max_angle_deg']<12)
    return dict(meta=meta,frames=frames,history=hist,state=st,prefix=prefix,rng=rng,gate=gate,
      valid=ok,five=phys[K-B:,14:19]>=.05,g=G,G=avg(G),P=avg(P),z=avg(Fz),
      tip=tip[L:],obj=obj[L:],post=x['object_post'][L:],com=x['com'][L:],W=w[L:],raw=raw[L:],shear=shear[L:,:,:2],
      q=x['joint_q'][K:],abduct=x['joint_q'][:,12].astype(float),cmd=cmd,arm=x['commands'][:,0:6],action=act,normal=phys[:,14:19],S=S,
      length=x['length_m'],goal=x['goal'],refval=val)
def compare(ref,x):
    dg=np.abs(x['g'][L:]-ref['g'][L:])
    ds=dist(x['shear']-ref['shear'])
    mm=max(dist(x[key][:,:3]-ref[key][:,:3]) for key in ('obj','post'))*1e3
    ar=Rot.from_quat(ref['post'][:,[4,5,6,3]])
    ax=Rot.from_quat(x['post'][:,[4,5,6,3]])
    angle=np.degrees((ar.inv()*ax).magnitude()).max()
    eq=lambda k:np.array_equal(x[k],ref[k])
    ok=bool(dg.max()<=.005 and ds<=.005 and mm<=.05 and all(map(eq,['cmd','arm','action','five','prefix','state'])) and ref['valid'] and x['valid'])
    overflow=np.flatnonzero(dg>.005)
    first=overflow[0]/1.92 if len(overflow) else None
    return dict(**x['meta'],pass_replay=ok,physical_prefix=eq('prefix'),state=eq('state'),history=eq('history'),
                rng_fingerprint=eq('rng'),action=eq('action'),target=eq('cmd'),arm=eq('arm'),contact=eq('five'),
                G_max_N=dg.max(),G_25ms_avg_max_N=peak(block(x['g'][L:]-ref['g'][L:])),first_over_005_ms=first,G_rms_N=np.sqrt((dg**2).mean()),G_first_N=dg[0],G_last100_N=abs(window(x['G']-ref['G'])),
                shear_max_N=ds,position_mm=mm,angle_deg=angle,first_tip_um=1e6*dist(x['tip'][0,:,:3]-ref['tip'][0,:,:3]),
                first_com_um=1e6*dist(x['com'][0,:,:3]-ref['com'][0,:,:3]),first_obj_um=1e6*dist(x['obj'][0,:3]-ref['obj'][0,:3]),
                taxel_max_N=peak(x['raw']-ref['raw']),joint_max_rad=peak(x['q']-ref['q']),
                exact_trace=all(map(eq,['raw','cmd','arm','tip','post','obj','W','shear','q','com'])))
def evaluate(ref,x):
    tag=x['meta']['mode']
    v=x['refval']
    d=x['G']-ref['G']
    dsub=x['g'][L:]-ref['g'][L:]
    tr=x['length']
    move=(tr[K-1]-tr[K+H-1])*1e6
    net=(ref['length'][-B:].mean(0)-tr[-B:].mean(0))*1e6
    pre=(tr[K-B:K].mean(0)-tr[-B:].mean(0))*1e6
    target=(x['cmd'][K-1]-x['cmd'][K+H-1])[CABLE]*1e6
    actual_delta=(x['cmd'][K-1]-x['cmd'][-1])[CABLE]*1e6
    req=v*SPEED[CABLE]*.025*1e6
    fail=np.flatnonzero(dsub*np.sign(v)<=.010)
    settle=(fail[-1]+1)/1.92 if len(fail) and fail[-1]+1<len(dsub) else None
    contact=x['normal'][K-B:].min(0)
    val=x['G'][K-B:K].mean()
    delta0=(x['cmd'][K-1]-x['goal'])*SIGN
    peak480=dist(np.diff(avg(x['shear']),axis=0))*480
    return dict(**x['meta'],prefix_equal=x['prefix']==ref['prefix'],state_equal=x['state']==ref['state'],
        history_equal=x['history']==ref['history'],rng_equal=x['rng']==ref['rng'],value=v,
        valid=x['valid'],five=x['five'].all(),clipped=peak(target-req)>1e-6,
        headroom_close_um=min((HI-delta0)[CABLE])*1e6,headroom_open_um=min((delta0-LO)[CABLE])*1e6,
        abduction_delta_rad=x['cmd'][K+H-1,4]-x['cmd'][K-1,4],
        abduction_actual_rad=x['abduct'][K+H-1]-x['abduct'][K-1],
        dc_um=target.mean(),dc_end_um=actual_delta.mean(),
        tendon_25ms_um=move.mean(),tendon_net_um=net.mean(),tendon_end_um=pre.mean(),
        G_pre_N=val,G_end_N=window(x['G']),P_end_N=window(x['P']),Fz_end_N=window(x['z']),
        dG_net_N=window(d),dG_pre_N=window(x['G'])-val,dG_25ms_N=dsub[48],dG_block1_N=d[K:K+H].mean(),
        dG_net_max_N=peak(dsub),settled_010_ms=settle,
        Smax_40Hz_N_s=x['S'][K//12-1:].max(),Smax_480Hz_N_s=peak480,
        **{f'min_{name}_N':y for name,y in zip(['index','middle','ring','pinky','thumb'],contact)},
        **{f'{key}{j}_um':w for key,row in [('request',req),('target',target),('move',move),('net',net)] for j,w in enumerate(row)})
def criterion(res,replay,amp):
    lo,hold,hi=res[f'm{amp}'],res['ref'],res[f'p{amp}']
    it=[lo,hold,hi,res['repeat']]
    re=replay['G_max_N']
    gap=min(-lo['dG_net_N'],hi['dG_net_N'])
    pre=min(-lo['dG_pre_N'],hi['dG_pre_N'])
    fast=min(-lo['dG_25ms_N'],hi['dG_25ms_N'])
    early=min(-lo['dG_block1_N'],hi['dG_block1_N'])
    physical=all(r['valid'] and r['five'] for r in it)
    motion=all(r[key]*np.sign(r['value'])>0 for r in (lo,hi) for key in ('dc_um','tendon_25ms_um','tendon_net_um','tendon_end_um'))
    replayable=replay['pass_replay'] and all(r['prefix_equal'] and r['state_equal'] for r in it)
    ok=physical and motion and replayable
    return dict(i=lo['i'],shape=lo['shape'],g=lo['g'],speed=amp/100,replayable=replayable,physical=physical,motion=motion,
        G_lo_N=lo['G_end_N'],G_zero_N=hold['G_end_N'],G_hi_N=hi['G_end_N'],gap_min_N=gap,change_pre_min_N=pre,
        error_max_N=re,net_only_010=gap>max(.01,3*re),fast_010=fast>max(.01,3*re),block1_010=early>max(.01,3*re),
        **{f'pass_{mg:03}':bool(ok and min(gap,pre)>max(mg/1000,3*re)) for mg in [5,10,20]})
def main():
    (O/'observations').mkdir(exist_ok=True)
    partial='--partial' in sys.argv
    out={k:[] for k in ['frames','replay','response','criteria','fingerprints','return']}
    traces={}
    for i in range(1,9):
        result={}
        obs={}
        for tag in modes:
            if partial and not (D/f'{i:02}_{tag}.npz').is_file():continue
            if tag!='ref' and not obs:continue
            x=inspect(i,tag)
            obs[tag]=x
            ref=obs['ref']
            out['frames'].append(x['frames'])
            out['fingerprints'].append(dict(**x['meta'],**{k:x[k] for k in ('prefix','state','history','rng')}))
            result[tag]=evaluate(ref,x)
            out['response'].append(result[tag])
            traces[f'{i:02}_{tag}']=x['g'][L-192:]
            if tag in ['repeat','restore']:
                pair=compare(ref,x)
                out['replay'].append(pair)
                if tag=='repeat':replay=pair
        for amp in [25,50]:
            if all(t in result for t in ['repeat',f'm{amp}',f'p{amp}']):out['criteria'].append(criterion(result,replay,amp))
        for tag,recent in [('mp','m50'),('pm','p50')]:
            if tag in result and recent in result:
                r=result[tag]
                x,y=obs[tag],obs[recent]
                out['return'].append(dict(i=i,shape=r['shape'],g=r['g'],mode=tag,first_25ms_same=
                    all(np.array_equal(x[k][:48],y[k][:48]) for k in ['raw','obj','post','W','com','tip']),
                    dG25ms_N=r['dG_25ms_N'],dG_peak_N=r['dG_net_max_N'],dG_end_N=r['dG_net_N'],
                    target_end_um=r['dc_end_um'],tendon_end_um=r['tendon_net_um'],five=r['five']))
        if result:print('audited',i,list(result),flush=True)
    if not partial:assert [len(v) for v in out.values()]==[72,16,72,16,72,16]
    for k,rows in out.items():table(k,rows)
    np.savez_compressed(O/'force_traces.npz',time_ms=np.arange(-192,1056)/1.92,**traces)
if __name__=='__main__':main()
