"""Open-loop calibration only. One new CPU PhysX world per case and intervention."""
import sys,os,time
from pathlib import Path
from types import SimpleNamespace
A=Path(__file__).resolve().parents[1]
SRC=A.parent/'source/FR5_Aero/rl'
sys.path.insert(0,str(SRC))
os.chdir(SRC)
i,mode=int(sys.argv[1]),sys.argv[2]
sys.argv=sys.argv[:1]
K=1248
N=K+264
from runtime import launch_parsed

def bench(_):
    from v15_rig import AdaptiveGrasp
    from v5_cases import Case
    import numpy as np, torch, json, copy, random
    import control as C
    from tendon import LINE
    from task import START
    from settings_shell import SUB
    kind=['round','box','hex','cup'][(i-1)%4]
    grams=([12.,50.] if kind=='cup' else [35.,60.])[(i-1)//4]
    case=Case('v16a',i,1616000+i,kind,grams,.70,.60,0.,0.,0.,0.,0.)
    seed=case.seed
    np.random.seed(seed);torch.manual_seed(seed);random.seed(seed)
    class Rig(AdaptiveGrasp):
        def _tick(self):
            v=super()._tick()
            if self.active:
                self.jhist.append(self.robot.data.joint_pos[0,self.hand].numpy().copy())
            return v
    def save(name,**data):
        dest=A/f'isaac/raw/{i:02}_{name}.npz'
        with open(dest.with_suffix('.tmp'),'wb') as f:np.savez_compressed(f,**data)
        os.replace(dest.with_suffix('.tmp'),dest)
    def emit(name):
        z=e.archive()
        x=np.asarray(e.jhist)
        assert len(x)==len(e.logs)
        z.update(controller='fixed_7d_increment',delta=np.asarray(e.poses_delta),
          action=np.asarray(e.actions),joint_q=x,kind=kind,reason=e.reason or '',
          length_m=np.asarray([e.tr.evaluate(q)[0][LINE] for q in x]),
          case_json=json.dumps(case.record()),tag=name,K=K,N=N,seed=seed)
        save(name,**z)
        print('SAVED',i,name,len(e.logs),e.reason,time.ctime())
    def run_action(name):
        amp=dict(ref=0.,repeat=0.,restore=0.,m25=-.25,p25=.25,m50=-.50,p50=.50,mp=-.50,pm=.50,p25b=.25)[name]
        while not e.reason and len(e.logs)<N:
            j=(len(e.logs)-K)//12
            gain=amp if j==0 else -amp if name in ('mp','pm') and j==1 else 0.
            e.step_trial(direction*gain)
        emit(name)
    e=Rig()
    try:
        e.plan=dict(profile='constant',dynamic=True,pulses=[],mass_g=grams,ramps=[],transport_rad=0.)
        e.jhist=[]
        e.reset_trial(case,24,1.7430617604303364,'calibrate')
        direction=np.array([1.]*4+[0.,1.,1.])
        desired=direction*C.SPEED*.075
        print('GATE',i,mode,e.gate_tick,e.reason,time.ctime())
        while not e.reason and len(e.logs)<K:
            diff=desired-(e.last_command-e.goal)*C.SIGN
            act=np.clip(diff/(C.SPEED*.025),-1,1)
            act[np.abs(diff)<1e-12]=0
            e.step_trial(act)
        if e.reason:
            emit(mode)
            return
        assert e.k==K+START and e.phase==K and e.lifted and SUB==4
        t=e.tactile
        s=t.fast
        q=e.robot.data.joint_pos.clone()
        v=e.robot.data.joint_vel.clone()
        obj=e.box.data.root_state_w.clone()
        save(mode+'_state',q=q.numpy(),v=v.numpy(),obj=obj.numpy(),history=s._history,tick=s._tick,
            micro_tick=t.micro_tick,previous=t.previous,k=e.k,phase=e.phase,last_command=e.last_command,
            last_arm=e.last_arm,target=e.target.numpy(),rate_prev=e.rate_prev,history_obs=e.history,
            rng_torch=torch.get_rng_state().numpy(),rng_np=str(np.random.get_state(legacy=True)[1].tolist()),rng_py=str(random.getstate()))
        print('BRANCH',i,mode,time.ctime())
        if mode!='ref':
            run_action(mode)
            return
        # Writeback experiment in the same live world. PhysX internal caches are not exposed.
        ls=[(a,len(a)) for owner in [e,t] for a in vars(owner).values() if isinstance(a,list)]
        keys='k phase prior air flying lifted reason last_command last_arm last hand_cmd command count_clip correction adjust offset history rate_prev rise_mm contact_pre'.split()
        snap=[(owner,key,copy.deepcopy(getattr(owner,key))) for owner,fields in [
            (e,keys),(t,'micro_tick previous peak_depth native_steps max_depth last_wrenches last_hit_table'.split()),
            (s,['_tick','_history'])] for key in fields if hasattr(owner,key)]
        target=e.target.clone()
        arm=e.arm_targets.clone()
        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
        run_action('ref')
        for a,n in ls:del a[n:]
        for owner,key,value in snap:setattr(owner,key,value)
        e.target.copy_(target);e.arm_targets.copy_(arm)
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
        e.robot.write_joint_state_to_sim(q,v)
        e.box.write_root_state_to_sim(obj)
        e.ctx.forward()
        assert len(e.logs)==K and e.k==K+START and len(e.micro)==K*SUB
        print('WRITEBACK',i,time.ctime())
        run_action('restore')
    finally:e.close()
launch_parsed(SimpleNamespace(show=False),bench)
