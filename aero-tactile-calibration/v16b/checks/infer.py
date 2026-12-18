"""Re-run saved actors on the executed observation streams, with no oracle labels."""
from pathlib import Path
import numpy as np, torch,json,hashlib,csv,sys
O=Path(__file__).resolve().parent;D=O.parent
sys.path.insert(0,str(D/'lower'))
from net import Policy,features
import control as C
torch.set_num_threads(1)
def verify(stage):
    suffix,weights,expected={'aggregate':('policy','initial',16),'stress':('stress','selected',16),'test':('*','selected',72)}[stage]
    model=D/f'ckpt/{weights}.pt'
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    actor=Policy(model)
    rows=[]
    for p in sorted((D/stage).glob(f'*_{suffix}.npz')):
        if p.stem.endswith('_state'):continue
        actor.reset()
        with np.load(p) as z:
            assert str(z['model_sha256'])==digest
            n=len(z['acted'])
            if stage!='aggregate':assert z['expert'].size==0
            if n:
                tax=z['taxels'];tip=z['tip'];cmd=z['commands'][:,6:];k=int(z['K'])
                idx=k+12*np.arange(n)-1
                assert np.array_equal(cmd[idx],z['obs_cmd']) and np.array_equal(tip[idx*4+3],z['obs_tip'])
                assembled=np.stack([tax[j-11:j+1].mean(0,dtype=float) for j in idx])
                obs_error=float(np.max(abs(assembled-z['obs'])))
                assert obs_error<1.e-6
                action=[];maxabs=0.
                goal=z['goal']
                for t,x,c,u in zip(z['obs'],z['obs_tip'],z['obs_cmd'],z['request']):
                    action.append(actor.step(t,x,c,goal,float(u)))
                    maxabs=max(maxabs,float(abs(actor.last_raw).max()))
                err=float(np.max(abs(np.stack(action)-z['acted'])))
                assert err<2e-6,(str(p),err)
                assert np.array_equal(z['acted'],z['action'][-n:])
            else:err=obs_error=maxabs=None
            rows.append(dict(stage=stage,file=p.name,seed=int(z['seed']),n=n,reason=str(z['reason']),
                         model=digest,preclip_max=maxabs,obs_error=obs_error,action_error=err))
    assert len(rows)==expected
    with (O/f'inference_{stage}.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    print(stage,len(rows),'steps',sum(r['n']for r in rows),'max preclip',max(r['preclip_max'] for r in rows if r['n']),
          'max action diff',max(r['action_error'] for r in rows if r['n']))
if __name__=='__main__':
    for stage in sys.argv[1:] or ['aggregate','test','stress']:verify(stage)
