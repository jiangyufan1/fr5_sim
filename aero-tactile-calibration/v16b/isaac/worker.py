import sys,os,time,hashlib,json
from pathlib import Path
from types import SimpleNamespace
B=Path(__file__).resolve().parents[1]
SRC=B.parent/'source/FR5_Aero/rl'
sys.path[:0]=[str(B/'lower'),str(SRC)]
os.chdir(SRC)
stage,ident,tag,ck=sys.argv[1:]
i=int(ident)
sys.argv=sys.argv[:1]
from runtime import launch_parsed
K=1248
def bench(_):
    from v15_rig import AdaptiveGrasp
    from tendon import LINE
    from skills import scenario,schedule,demo
    from task import START
    import control as C
    import numpy as np, torch, random
    case,preload=scenario(stage,i)
    seed=case.seed
    np.random.seed(seed);torch.manual_seed(seed);random.seed(seed)
    request=schedule(stage,tag,seed)
    N=K+12*len(request)
    pulse=[]
    if stage=='stress':
        pulse=[(K+24*12,K+36*12,(-1 if i<=8 else 1)*(1.45 if i%8 in [0,5,6,7] else .95))]
    model=None
    h=''
    if ck!='none':
        from net import Policy
        path=B/'ckpt'/ck
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        model=Policy(path)
        model.reset()
    assert (model is None)==(stage in ['train','dev'])
    class Rig(AdaptiveGrasp):
        def _tick(self):
            v=super()._tick()
            if self.active:self.jhist.append(self.robot.data.joint_pos[0,self.hand].numpy().copy())
            return v
    def save(suffix,**data):
        dest=B/stage/f'{i:02}_{tag}{suffix}.npz'
        with open(dest.with_suffix('.tmp'),'wb') as f:np.savez_compressed(f,**data)
        os.replace(dest.with_suffix('.tmp'),dest)
    e=Rig()
    traj=[];expert=[];actions=[]
    try:
        e.plan=dict(profile='constant',dynamic=True,pulses=[],mass_g=case.mass_g,ramps=[],transport_rad=0.)
        e.jhist=[]
        e.reset_trial(case,24,1.7430617604303364,'calibrate')
        e.events=pulse
        direction=np.array([1.]*4+[0.,1.,1.])
        desired=direction*C.SPEED*preload
        print('GATE',stage,i,tag,e.gate_tick,e.reason,time.ctime())
        while not e.reason and len(e.logs)<K:
            diff=desired-(e.last_command-e.goal)*C.SIGN
            act=np.clip(diff/(C.SPEED*.025),-1,1)
            act[np.abs(diff)<1e-12]=0
            e.step_trial(act)
        if not e.reason:
            assert e.k==K+START and e.phase==K and e.lifted
            t=e.tactile;s=t.fast
            save('_state',q=e.robot.data.joint_pos.numpy(),v=e.robot.data.joint_vel.numpy(),obj=e.box.data.root_state_w.numpy(),
                history=s._history,tick=s._tick,micro_tick=t.micro_tick,previous=t.previous,k=e.k,phase=e.phase,last_command=e.last_command,
                last_arm=e.last_arm,target=e.target.numpy(),rate_prev=e.rate_prev,history_obs=e.history)
            print('BRANCH',i,tag,time.ctime())
        for u in request:
            if e.reason:break
            tax=np.mean(e.forces[-12:],axis=0).astype(np.float32)
            tip=e.tip_trace[-1].copy()
            cmd=e.last_command.copy()
            traj.append((tax,tip,cmd))
            if stage in ('train','dev','aggregate'):expert.append(demo(tax,u))
            act=expert[-1] if model is None else model.step(tax,tip,cmd,e.goal,float(u))
            assert act.shape==(7,) and np.isfinite(act).all() and abs(act).max()<=1
            actions.append(act)
            e.step_trial(act)
        z=e.archive()
        x=np.asarray(e.jhist)
        z.update(controller='conditional_lower' if model else 'demo',delta=np.asarray(e.poses_delta),
            action=np.asarray(e.actions).reshape(-1,7),joint_q=x,kind=case.kind,reason=e.reason or '',
            length_m=np.asarray([e.tr.evaluate(q)[0][LINE] for q in x]),
            case_json=json.dumps(case.record()),tag=tag,K=K,N=N,seed=seed,stage=stage,preload_s=preload,
            request=request,acted=np.asarray(actions).reshape(-1,7),expert=np.asarray(expert).reshape(-1,7),
            obs=np.asarray([r[0] for r in traj],np.float32).reshape(-1,5,10,6,3),
            obs_tip=np.asarray([r[1] for r in traj]).reshape(-1,5,7),
            obs_cmd=np.asarray([r[2] for r in traj]).reshape(-1,7),pulse=np.asarray(pulse).reshape(-1,3),
            model_sha256=h)
        save('',**z)
        print('SAVED',stage,i,tag,len(e.logs),len(actions),e.reason,time.ctime())
    finally:e.close()
launch_parsed(SimpleNamespace(show=False),bench)
