"""Post-freeze local sensitivity, on development inputs only. Not a mechanics test."""
from pathlib import Path
import sys, csv, json
import torch, numpy as np
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D/'lower'))
from net import Policy
import control as C
torch.set_num_threads(1)
policy=Policy(D/'ckpt/selected.pt')
rows=[]
for p in sorted((D/'dev').glob('*_demo.npz')):
    with np.load(p) as z:
        t,tip,cmd,goal=z['obs'][0],z['obs_tip'][0],z['obs_cmd'][0],z['goal']
        for u in (-.5,-.25,.25,.5):
            for j in range(4):
                acts=[]
                for coef in (.95,1.05):
                    t_in=t.copy()
                    t_in[j,:,:,2]*=coef
                    policy.reset()
                    acts.append(policy.step(t_in,tip,cmd,goal,u))
                diff=acts[0]-acts[1]
                rows.append(dict(i=p.stem,u=u,digit=j,delta_own=diff[j],delta_common=diff[C.CABLE].mean(),
                            delta_vs_other=diff[j]-np.delete(diff[:4],j).mean(),
                            **{f'delta_{k}':a for k,a in enumerate(diff)}))
with open(D/'checks/sensitivity.csv','w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
results={}
for k in range(4):
    a=[r for r in rows if r['digit']==k]
    x=np.array([r['delta_own'] for r in a]);y=np.array([r['delta_common'] for r in a])
    results[str(k)]=dict(pairs=len(x),expected=int((x>0).sum()),mean=float(x.mean()),min=float(x.min()),max=float(x.max()),common_abs_max=float(abs(y).max()))
print(results)
(D/'checks/sensitivity.json').write_text(json.dumps(results,indent=2)+'\n')
