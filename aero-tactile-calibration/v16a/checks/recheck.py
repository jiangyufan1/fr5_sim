"""Recompute paired force from the raw arrays using direct quaternion application."""
import csv,hashlib,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
A=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((A/'analysis/response.csv').open()))
assert len(rows)==72
err=[]; delta=[]; ev=[]
for r in rows:
    stem=f'{int(r["i"]):02}_{r["mode"]}'
    with np.load(A/f'isaac/raw/{stem}.npz') as a:
        assert len(a['physical'])==1512 and not a['reason'].item()
        raw=a['raw'][-1248:].sum((2,3),dtype=np.float64)
        tip=a['tip'][-1248:]
        obj=a['object_pre'][-1248:]
        q=Rotation.from_quat(tip[..., [4,5,6,3]].reshape(-1,4))
        # Sensor (x,y,z) is distal (x,z,-y) as a vector, then negate for action on object.
        vec=q.apply((raw[:,:,[0,2,1]]*[-1.,-1.,1.]).reshape(-1,3)).reshape(-1,5,3)
        o=Rotation.from_quat(obj[:,[4,5,6,3]]).inv()
        axis=np.sign(o.apply([1,0,0])[:,2])
        g=np.maximum(0,np.minimum(o.apply(vec[:,:4].sum(1))[:,2]*axis,-o.apply(vec[:,4])[:,2]*axis))
        if r['mode']=='ref':base=g.copy()
        net=g-base
        err.append(max(abs(g[-192:].mean()-float(r['G_end_N'])),abs(g[:192].mean()-float(r['G_pre_N']))))
        delta.append(max(abs(net[-192:].mean()-float(r['dG_net_N'])),abs(net[240]-float(r['dG_25ms_N'])),abs(net[192:240].mean()-float(r['dG_block1_N']))))
        fe=a['raw'][-1248:].astype('float64').reshape(-1,4,5,10,6,3).mean(1)[...,2].clip(0).sum((2,3))
        assert (fe.min()>=.05)==(r['five']=='True')
        ev.append(fe.min())
        assert np.max(abs(a['commands'][1248:,10]-a['commands'][1247,10]))<1.e-12
        assert a['monitor'][-1248:,1:5].max()<.001
        assert not a['duplicate_contacts'] and a['in_domain'].all()
assert max(err)<1e-5 and max(delta)<1e-5
h=json.load(open(A/'mj/audit/hashes.json'))
assert all(hashlib.sha256((A/'mj'/p).read_bytes()).hexdigest()==v for p,v in h.items())
summary=dict(isaac_records=len(err),max_grip_recompute_N=max(err),max_paired_recompute_N=max(delta),
         min_finger_N=min(ev),mujoco_verified=len(h))
print(summary)
(A/'checks/independent.json').write_text(json.dumps(summary,indent=2)+'\n')
