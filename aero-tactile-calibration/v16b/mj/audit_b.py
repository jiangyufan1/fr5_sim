"""Recompute transmission, force, and pass flags independently of the experiment loop."""
from pathlib import Path
import csv, sys, os, json
import numpy as np
from evaluate import HERE, A, B, r, cal, SCHEDULE, COUNT, schedule, sha, load, policy, Sanity
import audit as v16a

step=r.control.SPEED*.025
idx=np.asarray(r.control.CABLE)
ls=[0,4,8,12,16,17]
def ab(x):return np.max(np.abs(x))
def vec(x):return np.linalg.norm(x,axis=-1).max()
def write(path,rows):
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        wr.writeheader();wr.writerows(rows)
def compare(a,b):
    keys=['state','taxel','wrench','post','min_sub','cmd','checks','tendon','normal','G']
    g=ab(a['G']-b['G'])
    s=vec(a['Ft']-b['Ft'])
    xyz=vec(a['post'][:,:,:3]-b['post'][:,:,:3])*1000
    exact=all(np.array_equal(a[k],b[k]) for k in keys)
    return dict(exact=exact,match_cmd=np.array_equal(a['cmd'],b['cmd']),max_G_N=g,max_Ft_N=s,
        max_xyz_mm=xyz,replay_ok=(g<=.005 and s<=.005 and xyz<=.05))
def step_metrics(pre,x,tag,actor,snap):
    commands=x['cmd']
    cmd0=pre['cmd'][-1]
    np.testing.assert_array_equal(cmd0,snap['cmd'])
    np.testing.assert_array_equal(x['tip'][0],snap['last'][:5])
    np.testing.assert_array_equal(x['request'],schedule(tag))
    np.testing.assert_array_equal(pre['post'][-1,-1,:7],x['state'][0,0,16:23])
    np.testing.assert_array_equal(x['state'][0,0,:23],snap['integration'][1:24])
    assert x['tip'].shape==(22,5,7) and x['action'].shape==(22,7)
    lows,highs=r.control.bounds(r.goal,r.tr.limits)
    assert ((commands>=lows)&(commands<=highs)).all()
    actor.reset()
    stream=[]
    segment=cmd0
    prev=cmd0
    for t,u in enumerate(x['request']):
        k=t*12
        obs=(pre['taxel'][-12:] if t==0 else x['taxel'][k-12:k]).mean(0).astype(np.float32)
        row=actor.step(obs,x['tip'][t].copy(),prev.copy(),r.goal.copy(),float(u))
        act=x['action'][t]
        np.testing.assert_array_equal(row,act)
        preclip=x.get('preclip',x['action'])[t]
        np.testing.assert_array_equal(preclip,getattr(actor,"last_raw",row))
        np.testing.assert_array_equal(preclip.clip(-1,1),act)
        assert ab(act)<=1.
        expected=prev+np.arange(1,13)[:,None]*act*r.control.SIGN*r.control.SPEED/480
        execs=commands[k:k+12]
        np.testing.assert_allclose(np.clip(expected,lows,highs),execs,rtol=0,atol=1.e-15)
        d=(execs[-1]-prev)*r.control.SIGN
        total=(execs[-1]-cmd0)*r.control.SIGN
        common=(d[idx]/step[idx]).mean()
        error=abs(common-u)
        if u:
            segment=execs[-1]
        zero_drift=0. if u else ab(((segment-execs)[:,idx]*1e6).mean(1))
        stream.append(dict(j=t,u=u,common=common,error=error,ok_025=(error<=.025),
           step_um=d[idx].mean()*1e6,net_um=total[idx].mean()*1e6,zero_drift_um=zero_drift,
           abduction_rad=d[4],action_peak=ab(act),raw_peak=ab(preclip),speed_saturated=ab(act)>=1.-1.e-6,
           velocity_cropped=ab(preclip)>1,spread=np.ptp(act[idx]),
           cropped=ab(expected-execs)>1e-12,
           at_position_limit=min((execs-lows).min(),(highs-execs).min())<=1e-12,
           **{f'a{j}':a for j,a in enumerate(act)}))
        prev=execs[-1]
    return stream
def line(q):
    return r.tr.evaluate(q)[0][ls]
def stats(b,x,z,tag,steps):
    current=x['G'].reshape(-1)
    d=current-z['G'].reshape(-1)
    dd=d.reshape(-1,48).mean(1)
    v=x['request'][0]
    sign=np.sign(v)
    each=dd*sign>.010
    after=np.flatnonzero(np.logical_and.accumulate(each[::-1])[::-1])
    t_ms=(after[0]+1)*25 if len(after) else None
    pre=b['G'].mean()
    now=x['G'][-48:].mean()
    q=x['state'][:,0,:16]
    move=(line(q[0])-line(q[12]))*1e6
    tendon=x['tendon'][-48:].mean(0)
    net=(z['tendon'][-48:].mean(0)-tendon)*1e6
    tendon_before=(b['tendon'].mean(0)-tendon)*1e6
    f=np.vstack([b['Ft'][-1:],x['Ft']])
    src=x['request']
    y=np.array([s['common'] for s in steps])
    nz=src!=0
    err=ab(y-src)
    cmddrift=max(s['zero_drift_um'] for s in steps)
    track=(err<=.025 and cmddrift<=1 and ((y[nz]*src[nz])>0).all())
    return dict(**v16a.validity(x),value=v,target_error=err,
        active_mean_error=abs(y[nz]-src[nz]).mean() if nz.any() else None,
        max_hold_drift_um=cmddrift,track=track,
        clipped_steps=sum(s['cropped'] for s in steps),
        speed_sat_steps=sum(s['speed_saturated'] for s in steps),
        limit_steps=sum(s['at_position_limit'] for s in steps),
        dc_um=steps[0]['step_um'],target_end_um=steps[-1]['net_um'],
        angle_target_rad=x['cmd'][11,4]-b['cmd'][-1,4],angle_measured_rad=q[12,12]-q[0,12],
        tendon_25ms_um=move.mean(),tendon_end_um=tendon_before.mean(),tendon_net_um=net.mean(),
        G_pre_N=pre,G_end_N=now,P_end_N=x['P'][-48:].mean(),dG_pre_N=now-pre,
        dG_end_N=d[-192:].mean(),dG_peak_N=ab(d),dG_block1_N=dd[0],dG_25ms_N=d[48],
        dG_125to200ms_N=dd[5:8].mean(),dG_3rd_N=dd[2],stable_block_end_ms=t_ms,
        Fz_end_N=x['wrench'][-48:,:,5,2].mean(),shear_peak_Ns=vec(np.diff(f,axis=0))*480.,
        **{f'move{j}_um':a for j,a in enumerate(move)},
        **{f'net{j}_um':a for j,a in enumerate(net)},
        **{f'min_{k}_N':a for k,a in zip(['index','middle','ring','pinky','thumb'],x['digit'].min(0))},
        **{f'dG{(j+1)*25}ms_N':a for j,a in enumerate(dd)})
def pairs_for_scene(info,R,pre,tests):
    hold=R['hold']
    repeatable=all(t['exact'] and t['replay_ok'] for t in tests)
    error_peak=max(t['max_G_N']for t in tests)
    def physical(row):return row['valid'] and row['five']
    prefix=v16a.validity(pre)
    hold_ok=(hold['track'] and abs(hold['dG_pre_N'])<=.005 and physical(hold) and physical(prefix))
    pairs=[]
    for value in [25,50]:
        a,c=R[f'lo{value}'],R[f'hi{value}']
        signs=all(np.sign(row['value'])*row[k]>0 for row in [a,c]
                     for k in ['dc_um','tendon_25ms_um','tendon_end_um','tendon_net_um'])
        stable=all(physical(z) for z in [prefix,a,hold,c])
        track=all(z['track']for z in [a,c,hold])
        gap=min(-a['dG_end_N'],c['dG_end_N'])
        before=min(-a['dG_pre_N'],c['dG_pre_N'])
        fast=min(-a['dG_25ms_N'],c['dG_25ms_N'])
        block=min(-a['dG_block1_N'],c['dG_block1_N'])
        delay=[z['stable_block_end_ms'] for z in [a,c]]
        pairs.append(dict(**info,speed=value/100.,stable=stable,hold=hold_ok,track=track,motion=signs,
            replay=repeatable,error_peak_N=error_peak,gap_min_N=gap,initial_min_N=before,
            periodic_ms=max(delay) if all(delay) else None,
            G_lo_N=a['G_end_N'],G_zero_N=hold['G_end_N'],G_hi_N=c['G_end_N'],
            fast_010=fast>.01,block1_010=block>.01,
            basic_010=bool(repeatable and signs and stable and min(gap,before)>max(.01,3*error_peak)),
            **{f'pass_{g:03}':bool(repeatable and signs and stable and track and hold_ok and
                   min(gap,before)>max(g/1000,3*error_peak))for g in [5,10,20]}))
    def safe(tag):return physical(R[tag]) and R[tag]['track'] and hold_ok and repeatable
    lo=R['lo3']; mix=R['mix']
    pm_ok=safe('pm') and abs(R['pm']['dG_end_N'])<=.010
    mp_ok=safe('mp') and abs(R['mp']['dG_end_N'])<=.010
    lo3_ok=safe('lo3') and max(lo['dG_end_N'],lo['dG_pre_N'])<-.010 and lo['tendon_net_um']<0
    mix_ok=safe('mix') and mix['dG_125to200ms_N']<-.010 and abs(mix['dG_end_N'])<=.010
    case=dict(**info,hold=hold_ok,hold_drift_G_N=hold['dG_pre_N'],hold_drift_um=hold['max_hold_drift_um'],
              pass025=pairs[0]['pass_010'],pass050=pairs[1]['pass_010'],pm=pm_ok,mp=mp_ok,
              pm_G_N=R['pm']['dG_end_N'],mp_G_N=R['mp']['dG_end_N'],lo3=lo3_ok,mix=mix_ok,
              lo3_G_N=lo['dG_end_N'],lo3_more_N=R['lo25']['dG_end_N']-lo['dG_end_N'],
              mix_low_N=mix['dG_125to200ms_N'],mix_end_N=mix['dG_end_N'],
              all_physical=all(physical(x) for x in R.values()),all_tracking=all(x['track']for x in R.values()))
    case['all_pass']=all(case[k]for k in ('hold','pass025','pass050','pm','mp','lo3','mix','all_physical','all_tracking'))
    return pairs,case
def summary(actions,pairs,cases,steps):
    res=[]
    for kind in ['all',*sorted(set(x['kind'] for x in cases))]:
        for speed in [.25,.50]:
            p=[x for x in pairs if kind in ['all',x['kind']] and x['speed']==speed]
            vals=[x['periodic_ms'] for x in p if x['periodic_ms'] is not None]
            res.append(dict(kind=kind,speed=speed,n=len(p),
             **{key:sum(int(x[key])for x in p) for key in 'stable hold track motion replay fast_010 block1_010 basic_010 pass_005 pass_010 pass_020'.split()},
             **{key:np.mean([x[key]for x in p]) for key in 'G_lo_N G_zero_N G_hi_N'.split()},
             min_gap_N=min(x['gap_min_N'] for x in p),n_periodic=len(vals),
             min_periodic_ms=min(vals) if vals else None,max_periodic_ms=max(vals) if vals else None))
    groups=[]
    for name in SCHEDULE:
        if name=='repeat':continue
        group=[x for x in actions if x['tag']==name]
        groups.append(dict(tag=name,n=len(group),
             **{k:sum(int(x[k]) for x in group) for k in 'valid five track'.split()},
             **{k:np.mean([x[k]for x in group])for k in 'dc_um tendon_25ms_um tendon_net_um G_end_N P_end_N dG_pre_N dG_end_N dG_block1_N dG_25ms_N dG_125to200ms_N'.split()},
             max_absolute_dG_N=max(abs(x['dG_end_N']) for x in group),
             max_hold_drift_um=max(x['max_hold_drift_um'] for x in group)))
    return res,groups
def main(sanity=False):
    root=HERE/('sanity' if sanity else 'raw')
    dest=HERE/('sanity_review' if sanity else 'review')
    dest.mkdir(exist_ok=True)
    meta=json.loads((root/'manifest.json').read_text())
    assert meta['sanity']==sanity and meta['ids']==([1] if sanity else cal.IDS)
    if not sanity:
        assert all(sha(B.parent/p)==d for p,d in meta['files'].items())
        assert not meta['training'] and not meta['upper']
    actor=Sanity() if sanity else policy()
    actions=[]; comp=[]; allsteps=[];pairs=[];cases=[]
    for i in meta['ids']:
        d=A/f'raw/{i:02}'
        snap=load(d/'snapshot.npz')
        pre=v16a.get(d/'before.npz',48)
        cont=v16a.get(d/'continuous.npz',264)
        stat=json.loads((d/'status.json').read_text())
        info={k:stat[k] for k in ('id','kind','mass_g','mu')}
        hist={}; metrics={}
        for tag in SCHEDULE:
            path=root/f'{i:02}/{tag}.npz'
            if sanity and tag=='mix' and not path.exists():path=HERE/'mix_sanity.npz'
            x=hist[tag]=v16a.get(path,264)
            stream=step_metrics(pre,x,tag,actor,snap)
            row=metrics[tag]=dict(**info,tag=tag,**stats(pre,x,hist['hold'],tag,stream))
            if tag!='repeat':
                actions.append(row)
                allsteps.extend([dict(**info,tag=tag,**a) for a in stream])
        tests=[
            dict(**info,replay='hold_vs_uninterrupted',**compare(hist['hold'],cont)),
            dict(**info,replay='hi25_repeat',**compare(hist['hi25'],hist['repeat']))]
        comp+=tests
        for tag,base,count in [('pm','hi50',12),('mp','lo50',12),('lo3','lo25',12),('mix','lo3',96)]:
            for k in ['state','taxel','G','wrench','cmd','post']:
                np.testing.assert_array_equal(hist[tag][k][:count],hist[base][k][:count])
        p,c=pairs_for_scene(info,metrics,pre,tests)
        pairs+=p;cases.append(c)
    result,group=summary(actions,pairs,cases,allsteps)
    for a,t in [('actions',actions),('replay',comp),('steps',allsteps),('pairs',pairs),('cases',cases),('summary',result),('groups',group)]:
        write(dest/f'{a}.csv',t)
    h={str(p.relative_to(HERE)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
    (dest/'hashes.json').write_text(json.dumps(h,indent=2)+'\n')
    counts={k:sum(int(row[k]) for row in cases)for k in 'hold pass025 pass050 pm mp lo3 mix all_physical all_tracking all_pass'.split()}
    active=[s for s in allsteps if s['u']!=0]
    summary_out=dict(n=len(cases),sanity=sanity,cases=counts,physical_branches=len(actions),
        ok_physical=sum(int(x['valid'] and x['five']) for x in actions),replay_pairs=len(comp),
        replay_exact=sum(int(x['exact']) for x in comp),min_N=min(x['contact_min_N'] for x in actions),
        min_sub_N=min(x['contact_min_sub_N'] for x in actions),peak_N=max(x['peak_N'] for x in actions),
        max_shift_mm=max(x['shift_max_mm'] for x in actions),max_rotation_deg=max(x['angle_max_deg']for x in actions),
        steps=len(allsteps),steps_passed=sum(int(x['ok_025']) for x in allsteps),active=len(active),
        active_passed=sum(int(x['ok_025']) for x in active),
        MAE_active=float(np.mean([x['error'] for x in active])),max_error=max(x['error']for x in allsteps),
        max_zero_drift_um=max(x['zero_drift_um'] for x in allsteps),max_abs_hold_G_N=max(abs(c['hold_drift_G_N']) for c in cases),
        max_abs_pm_G_N=max(abs(c['pm_G_N']) for c in cases),max_abs_mp_G_N=max(abs(c['mp_G_N']) for c in cases),
        max_abs_mix_G_N=max(abs(c['mix_end_N']) for c in cases),
        speed_sat=sum(int(s['speed_saturated'])for s in allsteps),
        velocity_clipped=sum(int(s['velocity_cropped'])for s in allsteps),
        mean_active_spread=float(np.mean([s['spread']for s in active])),
        max_active_spread=max(s['spread'] for s in active),
        max_active_abduction_rad=max(abs(s['abduction_rad'])for s in active),
        clipped=sum(int(s['cropped'])for s in allsteps),at_limit=sum(int(s['at_position_limit'])for s in allsteps))
    (dest/'overall.json').write_text(json.dumps(summary_out,indent=2)+'\n')
    print(json.dumps(summary_out,indent=2));print('hashed raw files',len(h))
if __name__=='__main__':main('--sanity' in sys.argv)
