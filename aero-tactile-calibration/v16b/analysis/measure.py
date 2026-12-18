"""V16-B. Independently audit the frozen Isaac records. No Isaac or policy imports.
 Run from any directory: python -B measure.py
 --check-a validates code on historical V16-A controls in memory, never writes.
 --partial writes interim results under analysis/partial, omitting incomplete sets.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
A=ROOT.parent/'v16a'
SOURCE=ROOT.parent/'source/FR5_Aero'
sys.path[:0]=[str(SOURCE),str(SOURCE/'rl')]
from control import SPEED,SIGN,CABLE,bounds
from tendon import Transmission,LINE
from settings import FINGERS
TR=Transmission()
K=1248
H=12
N=1512
B=48
L=K*4
CH=np.array(CABLE)
MAX_STEP=SPEED/40.
TOL=.025
EFFECT=.010
REPLAY=.005
DRIFT_UM=1.
KINDS={'round':'圆柱','box':'方柱','hex':'六棱柱','cup':'薄壁杯'}
REQUESTS={
    'ref':[], 'repeat':[], 'm25':[-.25], 'p25':[.25], 'm50':[-.5], 'p50':[.5],
    'mp':[-.5,.5], 'pm':[.5,-.5], 'mix':[-.25]*3+[0.]*5+[.25]*3
}
WINDOW=(N-K)//H
def requests(tag):
    r=REQUESTS[tag]
    return np.asarray(r+[0.]*(WINDOW-len(r)))
def table(dst,name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (dst/(name+'.csv')).open('w',newline='') as stream:
        wr=csv.DictWriter(stream,fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        y=np.ascontiguousarray(a)
        h.update(f'{y.shape},{y.dtype}'.encode())
        h.update(y.tobytes())
    return h.hexdigest()
def peak(x):return float(np.max(np.abs(x)))
def normmax(x):return float(np.linalg.norm(x,axis=-1).max())
def avg(x,count=4):return x.reshape((-1,count)+x.shape[1:]).mean(1)
def scalar(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def alltags(i,dir_,tags):
    return all((dir_/f'{i:02}_{tag}.npz').exists() and (dir_/f'{i:02}_{tag}_state.npz').exists() for tag in tags)
def times_to_settle(x,threshold=EFFECT):
    ok=x>threshold
    idx=np.flatnonzero(np.logical_and.accumulate(ok[::-1])[::-1])
    return int(idx[0]) if len(idx)>0 else None
def read(path,i,tag,check_a=False):
    """Check trajectory consistency, compute forces and audit branch metadata."""
    stem=f'{i:02}_{tag}'
    filename=path/(stem+'.npz')
    state=path/(stem+'_state.npz')
    with np.load(filename,allow_pickle=False) as z:
        keys='physical raw wrench taxels tip object_pre object_post com palm_post mass_target_g mass_trace_g interface_normal_N monitor in_domain action commands delta goal limits joint_q length_m'.split()
        x={k:z[k] for k in keys}
        meta={'i':i,'shape':str(z['kind']),'g':float(x['mass_target_g'][0]),'mode':tag}
        gate=int(z['gate_tick'])
        reason=str(z['reason'])
        n=len(x['physical'])
        assert int(z['substeps'])==4 and int(z['K'])==K and int(z['N'])==N
        assert str(z['tag'])==tag and n<=N
        assert all(np.isfinite(v).all() for v in x.values())
        duplicate=int(z['duplicate_contacts'])
        if check_a:
            model='scripted_a'
            req=requests(tag)
        else:
            model=str(z['model_sha256'])
            assert len(model)==64 and all(c in '0123456789abcdef' for c in model)
            req=z['request'].reshape(-1)
            assert np.array_equal(req,requests(tag)[:len(req)]) and (n<N or len(req)==WINDOW)
            assert str(z['stage'])=='test' and str(z['controller'])=='conditional_lower'
            assert not len(z['expert']) and not len(z['pulse'])
            assert len(z['obs'])==len(z['acted'])
            if n==N:
                x.update({k:z[k] for k in ['obs','obs_tip','obs_cmd','acted']})
                assert all(np.isfinite(x[k]).all() for k in ['obs','obs_tip','obs_cmd','acted'])
    raw=x['raw']; p=x['physical']; w=x['wrench']; tip=x['tip']; obj=x['object_pre']
    assert raw.shape==(4*n,5,10,6,3) and w.shape==(4*n,6,6) and tip.shape==(4*n,5,7)
    assert peak(p[:,0]-np.arange(n)/480)<1e-9
    assert np.allclose(x['mass_trace_g'],x['mass_target_g'],rtol=1.1e-5)
    fail=dict(**meta,reason=reason,complete=n==N and not reason,gate=gate,frames=n,model_sha256=model)
    if n<N or reason:
        # An early stop counts as failure. No imputed endpoint grip.
        return dict(meta=meta,complete=False,trial=dict(**fail,stable=False,five=False,execution=False),steps=[])
    assert 0<gate<=K and gate%H==0
    assert x['action'].shape==((n-gate)//H,7)
    action=x['action'][(K-gate)//H:].astype(float)
    assert peak(action)<=1.000001
    obs_err=0.
    if not check_a:
        ticks=np.arange(K,N,H)
        obs_err=peak(x['obs']-avg(x['taxels'][K-H:N-H].astype(float),H))
        assert obs_err<1e-6,(stem,obs_err)
        assert np.array_equal(x['acted'],action)
        assert np.array_equal(x['obs_cmd'],x['commands'][ticks-1,6:])
        assert np.array_equal(x['obs_tip'],tip[4*ticks-1])
    prefix=digest(raw[:L],p[:K],tip[:L],obj[:L],w[:L],x['object_post'][:L],x['com'][:L],
                  x['palm_post'][:L],x['commands'][:K],x['joint_q'][:K],x['action'][:(K-gate)//H])
    prefix_history=digest(raw[:L],tip[:L],obj[:L],w[:L])
    with np.load(state,allow_pickle=False) as z:
        state_sha=digest(*(z[k] for k in sorted(z.files)))
        hist_sha=digest(z['history'],z['tick']) if 'history' in z and 'tick' in z else state_sha
        if 'tick' in z:assert int(z['tick'])==L+192
        if 'micro_tick' in z:assert int(z['micro_tick'])==L+191
    # Cross-check the stored loads with an independent quaternion operation.
    # Sensor X,Y,Z axes coincide with link X,-Z,Y. The object sees the opposite force.
    local=raw.sum((2,3),dtype=np.float64)
    hand=Rotation.from_quat(tip[...,[4,5,6,3]].reshape(-1,4))
    ww=hand.apply((local[:,:,[0,2,1]]*[1.,1.,-1.]).reshape(-1,3)).reshape(-1,5,3)
    object_inv=Rotation.from_quat(obj[:,[4,5,6,3]]).inv()
    axis_sign=np.sign(object_inv.apply([1,0,0])[:,2])
    def clamp(applied):
        long=object_inv.apply(applied[:,:4].sum(1))[:,2]*axis_sign
        opp=-object_inv.apply(applied[:,4])[:,2]*axis_sign
        return np.minimum(long,opp).clip(0)
    G=clamp(-w[:,:5,:3])
    P=x['interface_normal_N'].sum(1)
    Fz=w[:,5,2]
    surface=x['taxels']
    normal=np.maximum(surface[...,2].astype(float),0).sum((2,3))
    raw_frame=raw.reshape(n,4,5,10,6,3).mean(1,dtype=np.float64)
    complete5=p[K-B:,14:19]>=.05
    in_scope=slice((K-B)*4,None)
    sub_normal=raw[in_scope,...,2].clip(0).sum((2,3),dtype=np.float64)
    sub_five=(sub_normal>=.05).all(1)
    forces=dict(**meta,observation_error_N=obs_err,steps=len(G),steps_eval=len(sub_five),reaction_error_N=normmax(ww.sum(1)+w[:,5,:3]),
                pad_error_N=normmax(ww-w[:,:5,:3]),grip_error_N=peak(G-clamp(-ww)),
                sensor_error_N=peak(raw_frame-surface),normal_error_N=peak(normal-p[:,14:19]),
                mass_error_g=peak(x['mass_trace_g']-x['mass_target_g']),duplicate=duplicate,
                force_peak_N=x['monitor'][in_scope,0].max(),external_N=peak(p[:,8]),
                table_reaction_N=x['monitor'][in_scope,3].max(),gap_min_mm=p[K-B:,2].min(),
                motion_max_mm=x['delta'][K-B:,0].max(),rotation_max_deg=x['delta'][K-B:,1].max(),
                substep_min_N=sub_normal.min(),substep_five_fraction=sub_five.mean(),
                frame_min_N=p[K-B:,14:19].min(),frame_five_fraction=complete5.all(1).mean())
    for k,v in forces.items():
        if k.endswith('_error_N'):assert v<1e-5,(stem,k,v)
    stable=bool(not duplicate and not reason and forces['gap_min_mm']>2. and forces['table_reaction_N']<=.001
                and forces['motion_max_mm']<5. and forces['rotation_max_deg']<12. and x['in_domain'][in_scope].all()
                and peak(x['monitor'][in_scope,1:3])==0 and forces['external_N']<1e-10)
    # Raw joint path lengths are recovered a second time through frozen routing.npz.
    length=x['length_m']
    measured=np.stack([TR.evaluate(q)[0][LINE] for q in x['joint_q'][K-B:]])
    path_error=peak(measured-length[K-B:])*1e6
    assert path_error<.001
    cmd=x['commands'][:,6:]
    lo,hi=bounds(x['goal'],x['limits'])
    starts=np.arange(K,n,H)
    ends=starts+H-1
    prev=cmd[starts-1]
    ideal=prev[:,None,:]+np.arange(1,13)[None,:,None]/12*MAX_STEP*SIGN*action[:,None,:].clip(-1,1)
    actual=cmd[K:].reshape((-1,H,7))
    command_error=peak((np.clip(ideal,lo,hi)-actual)/MAX_STEP)
    assert command_error<1e-6,(stem,command_error)
    applied=(cmd[ends]-prev)*SIGN/MAX_STEP
    common=applied[:,CH].mean(1)
    clipped=np.any(np.abs((ideal-actual)/MAX_STEP)>1e-6,axis=1)
    limit=np.logical_or(np.abs(cmd[ends]-lo)<1e-10,np.abs(cmd[ends]-hi)<1e-10)
    speed_hits=np.abs(action)>=1.-1e-6
    # Closing is positive. Abduction is a rotation and does not contribute to common closure.
    travel=(prev-cmd[ends])[:,CH]*1e6
    q_move=(length[starts-1]-length[ends])*1e6
    zero=req==0
    gap=np.abs(common-req)
    blocks=avg(G[L:],48)
    s=avg(local[:,:,0:2],48)
    smax=np.linalg.norm(np.diff(s,axis=0),axis=-1).max(1)*40
    segment_baseline=cmd[K-1,CH]
    drifts=[];steps=[]
    for j,k in enumerate(starts):
        if zero[j] and (j==0 or not zero[j-1]):segment_baseline=prev[j,CH]
        drift=(segment_baseline-cmd[k:k+H,CH]).mean(1)*1e6 if zero[j] else np.zeros(12)
        drifts.append(peak(drift))
        observed=(x['obs'][j] if not check_a else surface[k-H:k].mean(0))
        loads=np.maximum(observed[...,2],0).sum((1,2))
        weak,strong=int(loads[:4].argmin()),int(loads[:4].argmax())
        one=dict(**meta,step=j+1,t_ms=(j+1)*25,request=req[j],common=common[j],
                 abs_error=gap[j],correct=gap[j]<=TOL,hold_max_drift_um=drifts[-1],
                 clipped=clipped[j].any(),at_limit=limit[j].any(),speed_rail=speed_hits[j].any(),
                 command_um=travel[j].mean(),actual_um=q_move[j].mean(),
                 actual_normalized=(q_move[j]*1e-6/MAX_STEP[CH]).mean(),
                 abduction_rad=cmd[ends[j],4]-prev[j,4],actual_abduction_rad=float(x['joint_q'][ends[j],12]-x['joint_q'][k-1,12]),
                 G_N=blocks[j],P_N=P[k*4:(k+H)*4].mean(),Fz_N=Fz[k*4:(k+H)*4].mean(),
                 min_finger_N=p[k:k+H,14:19].min(),Smax_N_s=smax[k//H-1],
                 weak_long=FINGERS[weak],strong_long=FINGERS[strong],spread_long_N=loads[strong]-loads[weak],
                 weak_minus_strong=applied[j,weak]-applied[j,strong],
                 **{f'contact_{name}_N':v for name,v in zip(FINGERS,loads)},
                 **{f'a{m}':v for m,v in enumerate(action[j])},
                 **{f'applied{m}':v for m,v in enumerate(applied[j])},
                 **{f'target{m}_um':v for m,v in enumerate(travel[j])},
                 **{f'actual{m}_um':v for m,v in enumerate(q_move[j])})
        steps.append(one)
    a=p[K-B:,14:19]
    h=G[L-4*B:L].mean()
    g=G[-4*B:].mean()
    dG=g-h
    hold=max(drifts)<=DRIFT_UM and (tag not in ('ref','repeat') or abs(dG)<=REPLAY)
    t=dict(**fail,stable=stable,five=complete5.all(),substep_five=sub_five.all(),execution=bool((gap<=TOL).all()),
           max_abs_error=gap.max(),mean_abs_error=gap.mean(),hold_cmd_max_drift_um=max(drifts),hold=hold,
           clipped_blocks=clipped.any(1).sum(),clipped_channels=clipped.sum(),
           rail_blocks=speed_hits.any(1).sum(),limit_blocks=limit.any(1).sum(),
           G_pre_N=h,G_end_N=g,dG_pre_N=dG,P_end_N=P[-4*B:].mean(),Fz_end_N=Fz[-4*B:].mean(),
           value=req[0],applied=common[0],dc_um=travel[0].mean(),dc_end_um=(cmd[K-1,CH]-cmd[-1,CH]).mean()*1e6,
           tendon_25ms_um=q_move[0].mean(),tendon_end_um=(length[K-B:K]-length[-B:]).mean()*1e6,
           first_abduction_rad=steps[0]['abduction_rad'],net_abduction_rad=cmd[-1,4]-cmd[K-1,4],
           Smax_peak_N_s=smax[K//H-1:].max(),move_max_mm=forces['motion_max_mm'],angle_max_deg=forces['rotation_max_deg'],
           **{f'min_{key}_N':v for key,v in zip(FINGERS,a.min(0))},
           **{f'fraction_{key}':v for key,v in zip(FINGERS,complete5.mean(0))})
    f=dict(**meta,prefix=prefix,state=state_sha,contact_history=hist_sha,physical=prefix_history,
           commands=command_error,path_recovery_um=path_error,model_sha256=model)
    return dict(meta=meta,complete=True,trial=t,steps=steps,forces=forces,fp=f,req=req,
           G=G[L:],P=P[L:],tendon=length[K:],s=local[L:,:,:2],tip=tip[L:],obj=obj[L:],post=x['object_post'][L:],
           raw=raw[L:],w=w[L:],cmd=x['commands'][K:],action=action,five=complete5,q=x['joint_q'][K:])

def paired(ref,x):
    """Compare active results at identical times, never relative to a future hand posture."""
    d=x['G']-ref['G']
    net=(ref['tendon'][-B:]-x['tendon'][-B:]).mean(0)*1e6
    u=x['trial']['value']
    b=avg(d,48)
    first=times_to_settle(d*np.sign(u))
    sustained=times_to_settle(b*np.sign(u))
    equal=lambda k:x['fp'][k]==ref['fp'][k]
    t=x['trial']
    t.update(prefix_equal=equal('prefix'),state_equal=equal('state'),history_equal=equal('contact_history'),
             dG_net_N=d[-4*B:].mean(),dG_peak_N=peak(d),dG_25ms_N=d[48],dG_block1_N=b[0],
             dG_block2_N=b[1],dG_block3_N=b[2],dP_net_N=(x['P']-ref['P'])[-4*B:].mean(),
             tendon_net_um=net.mean(),**{f'net{j}_um':v for j,v in enumerate(net)})
    if t['mode'] in ('m25','p25','m50','p50'):
        t.update(sustained_substep_ms=first/1.92 if first is not None else None,
                 sustained_block_end_ms=(sustained+1)*25 if sustained is not None else None)
    for j,row in enumerate(x['steps']):
        row.update(dG_net_N=b[j],dG_pre_N=row['G_N']-t['G_pre_N'])
def replay(ref,x):
    result=dict(**x['meta'],pass_replay=False,exact=False)
    if not (ref['complete'] and x['complete']):return result
    t=x['trial']
    def eq(*keys):return all(np.array_equal(ref[k],x[k]) for k in keys)
    exact=eq('G','P','tip','s','post','obj','raw','w','cmd','action','five','q')
    sigmaG=peak(x['G']-ref['G'])
    errShear=normmax(x['s']-ref['s'])
    errPos=max(normmax(x[key][:,:3]-ref[key][:,:3]) for key in ['obj','post'])*1e3
    ok=(sigmaG<=REPLAY and errShear<=REPLAY and errPos<=.05 and eq('five','cmd','action')
          and t['prefix_equal'] and t['state_equal'] and t['stable'] and ref['trial']['stable'])
    return dict(**x['meta'],pass_replay=ok,exact=exact,G_max_N=sigmaG,shear_max_N=errShear,position_mm=errPos,
                action_equal=eq('action'),targets_equal=eq('cmd'),contact_equal=eq('five'),prefix_equal=t['prefix_equal'],
                state_equal=t['state_equal'],history_equal=t['history_equal'],taxel_max_N=peak(x['raw']-ref['raw']))
def all_true(items,key):
    return all(a.get(key,False) for a in items)
def judge(cases,rep,amp):
    hold=cases['ref']['trial']
    a,b=[cases[p+str(amp)]['trial'] for p in ['m','p']]
    all_=[a,b,hold,cases['repeat']['trial']]
    result=dict(i=hold['i'],shape=hold['shape'],g=hold['g'],speed=amp/100,pass_010=False,pass_v16a=False)
    if not all_true(all_,'complete'):return dict(**result,failures='early_stop')
    conditions=dict(replayable=rep['pass_replay'] and all_true(all_,'prefix_equal') and all_true(all_,'state_equal'),
        stable=all_true(all_,'stable'),five=all_true(all_,'five'),execution=all_true(all_,'execution'),
        hold=all_true(all_,'hold'),motion=all(t[k]*np.sign(t['value'])>0 for t in (a,b)
               for k in ('dc_um','tendon_25ms_um','tendon_end_um','tendon_net_um')))
    signal=lambda k:min(-a[k],b[k])
    size=min(signal('dG_net_N'),signal('dG_pre_N'))
    signal_min=max(EFFECT,3*rep['G_max_N'])
    v16a=all(conditions[k] for k in ('replayable','stable','five','motion')) and size>signal_min
    overall=all(conditions.values())
    reasons=[k for k,v in conditions.items() if not v]+(['force'] if size<=signal_min else [])
    result.update(**conditions,pass_v16a=v16a,force=size>signal_min,failures=','.join(reasons),
        G_lo_N=a['G_end_N'],G_zero_N=hold['G_end_N'],G_hi_N=b['G_end_N'],
        gap_min_N=signal('dG_net_N'),change_pre_min_N=signal('dG_pre_N'),
        fast_010=signal('dG_25ms_N')>signal_min,block1_010=signal('dG_block1_N')>signal_min,
        **{f'pass_{mg:03}':overall and size>max(mg/1000,3*rep['G_max_N']) for mg in [5,10,20]})
    return result
def reversal(data,rep,tag):
    x=data[tag]
    t=x['trial']
    y=data['m50' if tag=='mp' else 'p50']
    r=dict(**x['meta'],pass_return=False)
    if not all_true([data['ref'],x,y],'complete'):return r
    first=all(np.array_equal(x[k][:48],y[k][:48]) for k in ('raw','w','tip','obj','post'))
    ok=rep['pass_replay'] and first and all(t[k] for k in ('prefix_equal','state_equal','stable','five','execution','hold'))
    net=t['dG_net_N']
    r.update(pass_return=bool(ok and abs(net)<=EFFECT),first_25ms_same=first,
        target_end_um=t['dc_end_um'],tendon_net_um=t['tendon_net_um'],five=t['five'],stable=t['stable'],
        dG25ms_N=t['dG_25ms_N'],dG_end_N=net,dG_peak_N=t['dG_peak_N'],dG_pre_N=t['dG_pre_N'])
    return r
def repeated(data,rep):
    x=data['mix']
    t=x['trial']
    ref=data['ref']
    r=dict(**x['meta'],pass_sequence=False)
    if not all_true([x,ref],'complete'):return r
    # Three loose steps, five zero steps; use the last four zero steps before re-tightening.
    low=slice(48*4,48*8)
    drop=x['G'][low].mean()-ref['G'][low].mean()
    own=x['G'][low].mean()-t['G_pre_N']
    net=t['dG_net_N']
    ok=rep['pass_replay'] and all(t[k] for k in ('prefix_equal','state_equal','stable','five','execution','hold'))
    low_ok=max(drop,own)<-max(EFFECT,3*rep.get('G_max_N',0))
    recovered=abs(net)<=EFFECT
    r.update(pass_sequence=bool(ok and low_ok and recovered),low_ok=low_ok,recovered=recovered,
             G_pre_N=t['G_pre_N'],G_low_N=x['G'][low].mean(),G_end_N=t['G_end_N'],dG_low_N=drop,
             dG_low_pre_N=own,dG_end_N=net,stable=t['stable'],five=t['five'],target_end_um=t['dc_end_um'],
             tendon_end_um=t['tendon_net_um'],tendon_low_um=(ref['tendon'][48:96]-x['tendon'][48:96]).mean()*1e6)
    return r

def collect(dir_,ids,tags,check_a=False):
    results={key:[] for key in ('response','steps','frames','fingerprints','replay','criteria','return','mix')}
    traces={'time_ms':np.arange((N-K)*4)/1.92}
    for i in ids:
        x={tag:read(dir_,i,tag,check_a) for tag in tags}
        ref=x['ref']
        for tag,u in x.items():
            if u['complete'] and ref['complete']:
                paired(ref,u)
                traces[f'{i:02}_{tag}']=u['G']
                results['frames'].append(u['forces'])
                results['fingerprints'].append(u['fp'])
            results['response'].append(u['trial'])
            results['steps'].extend(u['steps'])
        rep=replay(ref,x['repeat'])
        results['replay'].append(rep)
        for amp in (25,50):
            if {f'm{amp}',f'p{amp}'}.issubset(x):
                results['criteria'].append(judge(x,rep,amp))
        for tag in ('mp','pm'):
            if tag in x:results['return'].append(reversal(x,rep,tag))
        if 'mix' in x:results['mix'].append(repeated(x,rep))
        print('Checked',i,'complete',sum(v['complete'] for v in x.values()),'replay',rep['pass_replay'],flush=True)
        del ref,x
    return results,traces

def counts(rows,key):
    return sum(bool(r.get(key,False)) for r in rows)
def stats(rows,key):
    arr=np.array([x[key] for x in rows if key in x and x[key] is not None],float)
    if not len(arr):return None
    return dict(n=len(arr),mean=arr.mean(),min=arr.min(),max=arr.max(),abs_max=peak(arr))
def summary(results):
    r=results['response'];steps=results['steps']; valid=[x for x in r if x['complete']]
    models={x['model_sha256'] for x in r}
    assert len(models)==1
    out=dict(cases=len(results['replay']),trials=len(r),model_sha256=next(iter(models)),
             trial_checks={k:counts(r,k) for k in ['complete','prefix_equal','state_equal','history_equal','stable','five','substep_five','hold','execution']},
             steps=len(steps),step_checks={k:counts(steps,k)for k in ['correct','clipped','speed_rail','at_limit']},
             active_steps=sum(x['request']!=0 for x in steps),
             active_correct=sum(x['request']!=0 and x['correct'] for x in steps),
             nonzero_max_error=stats([x for x in steps if x['request']!=0],'abs_error'),
             abs_error=stats(steps,'abs_error'),hold_drift_um=stats(steps,'hold_max_drift_um'),
             contact={k:stats(valid,f'min_{k}_N') for k in FINGERS},
             frame_metrics={k:stats(results['frames'],k) for k in ['frame_min_N','substep_min_N','motion_max_mm','rotation_max_deg','grip_error_N','reaction_error_N','observation_error_N','sensor_error_N']},
             replay={k:counts(results['replay'],k) for k in ('pass_replay','exact')},
             single={},double={},reversal={},mix={})
    for tag in ['ref','repeat','m25','p25','m50','p50']:
        q=[x for x in valid if x['mode']==tag]
        keys='value applied dc_um first_abduction_rad tendon_25ms_um tendon_net_um G_end_N P_end_N dG_net_N dG_pre_N dG_25ms_N dG_block1_N sustained_block_end_ms sustained_substep_ms'.split()
        out['single'][tag]={k:stats(q,k) for k in keys}
    for key in (.25,.5):
        q=[x for x in results['criteria'] if x['speed']==key]
        out['double'][str(key)]={k:counts(q,k) for k in ('pass_v16a','pass_005','pass_010','pass_020','fast_010','block1_010','motion','execution','hold')}
    for tag in ('mp','pm'):
        q=[x for x in results['return'] if x['mode']==tag]
        out['reversal'][tag]=dict(passed=counts(q,'pass_return'),dG_end_N=stats(q,'dG_end_N'))
    r=results['mix']
    if r:
        out['mix']=dict(passed=counts(r,'pass_sequence'),low_ok=counts(r,'low_ok'),recovered=counts(r,'recovered'),
                        dG_low_N=stats(r,'dG_low_N'),dG_end_N=stats(r,'dG_end_N'))
    initial=[x for x in steps if x['mode'] in ('m25','m50','p25','p50') and x['step']==1 and x['spread_long_N']>1e-6]
    out['distribution']=dict(single_step_count=len(initial),
        weak_more_tight_or_less_loose=sum(x['weak_minus_strong']>1e-6 for x in initial),
        weak_minus_strong=stats(initial,'weak_minus_strong'),
        max_abduction_rad=stats(initial,'abduction_rad'))
    return out

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-a',action='store_true')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    if args.check_a and args.partial:parser.error('Use one mode')
    tags=list(REQUESTS)
    if args.check_a:tags.remove('mix')
    inputs=A/'isaac/raw' if args.check_a else ROOT/'test'
    ids=list(range(1,9))
    dst=OUT
    if args.partial:
        dst=OUT/'partial'
        dst.mkdir(exist_ok=True)
        ids=[i for i in ids if alltags(i,inputs,tags)]
        if not ids:return
    results,traces=collect(inputs,ids,tags,args.check_a)
    out=summary(results)
    if args.check_a:
        with (A/'analysis/response.csv').open() as f:
            baselines={(int(x['i']),x['mode']):x for x in csv.DictReader(f)}
        assert len(results['response'])==64 and len(results['steps'])==64*22
        for row in results['response']:
            baseline=baselines[(row['i'],row['mode'])]
            for key in ('G_pre_N','G_end_N','dG_25ms_N','dG_net_N','tendon_net_um'):
                assert abs(row[key]-float(baseline[key]))<1e-8
        print('Historical checks passed',out['double'],out['reversal'])
        return
    selected_sha=hashlib.sha256((ROOT/'ckpt/selected.pt').read_bytes()).hexdigest()
    assert out['model_sha256']==selected_sha,'The recorded model is not the frozen selection'
    for key,rows in results.items():table(dst,key,rows)
    np.savez_compressed(dst/'force_traces.npz',**traces)
    (dst/'summary.json').write_text(json.dumps(out,default=scalar,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Model',out['model_sha256'],'status',out['trial_checks'])
    print('Steps',out['steps'],out['step_checks'],'active MAE',out['nonzero_max_error'])
    print('Paired pass',out['double'],'reversals',out['reversal'],'sequence',out['mix'])
if __name__=='__main__':run()
