"""Two lower-skill fits. Development is never included in the gradient data."""
import torch, numpy as np, math,csv,json,hashlib,sys,shutil,time,random,os
from pathlib import Path
from net import Lower,features,VERSION
import control as C
D=Path(__file__).resolve().parents[1]
P=D/'ckpt'
cfg=json.loads((D/'lower/config.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(stage,dev):
    count,tag={'train':(24,'demo'),'dev':(8,'demo'),'aggregate':(16,'policy')}[stage]
    rows=[];meta=[]
    for i in range(1,count+1):
        path=D/stage/f'{i:02}_{tag}.npz'
        with np.load(path,allow_pickle=False) as z:
            assert z['stage']==stage and z['seed']==dict(train=1611000,dev=1612000,aggregate=1613000)[stage]+i
            if stage=='aggregate':assert z['model_sha256']==sha(P/'initial.pt')
            n=len(z['acted']);u=z['request']
            assert len(u)==64 and n==len(z['expert']) and z['K']==1248
            meta.append(dict(file=str(path.relative_to(D)),sha256=sha(path),seed=int(z['seed']),steps=n,reason=str(z['reason'])))
            if n==0:continue
            t,a=features(z['obs'],z['obs_tip'],z['obs_cmd'],z['goal'])
            v=z['expert'];assert np.isfinite(v).all()
            assert np.max(abs(v[:,C.CABLE].mean(1)-u[:n]))<1e-6
            rows.append([np.pad(x,[(0,64-n)]+[(0,0)]*(x.ndim-1)) for x in [t,a,u[:n],v,np.ones(n)]])
    assert rows
    xy=[torch.as_tensor(np.stack(a),device=dev,dtype=torch.float32)for a in zip(*rows)]
    print(stage,len(rows),int(xy[-1].sum()),'steps',len(meta)-len(rows),'without observations')
    return xy,meta

def objective(policy,b):
    t,a,u,y,valid=b
    pred,_=policy(t,a,u)
    error=pred-y
    joint=pred[...,C.CABLE].mean(-1)-u
    loss=(error.square().mean(-1)+joint.square()+.5*error[...,4].square())
    return (loss*valid).sum()/valid.sum(),pred,joint

@torch.no_grad()
def score(net,b):
    net.eval()
    loss,pred,err=objective(net,b)
    u=b[2];m=(b[-1]>0)&(u!=0)
    err=err[m].abs()
    channel=(pred-b[3])[m]
    residual=channel[:,C.CABLE]
    return dict(score=math.sqrt(loss.item()),common_mae=err.mean().item(),common_max=err.max().item(),
      common_pass=(err<=.025).float().mean().item(),joint_mae=channel.abs().mean().item(),
      alloc_mae=(residual-residual.mean(1,keepdim=True)).abs().mean().item(),
      angle_mae=channel[:,4].abs().mean().item(),maxabs=pred.abs().max().item(),
      neutral=pred[(b[-1]>0)&(u==0)].abs().max().item())

def save(phase,epoch,net,optimizer,scheduler,metrics,seed):
    name=f'p{phase}_epoch{epoch:03}.pt'
    p=P/name
    if p.exists():raise FileExistsError(p)
    d=dict(version=VERSION,phase=phase,epoch=epoch,config=cfg,seed=seed,model=net.state_dict(),
        optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng_cpu=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state(),metrics=metrics,source_sha=sha(D/'lower/net.py'),
        dataset_sha=sha(P/f'phase{phase}_data.json'))
    torch.save(d,p.with_suffix('.tmp'));os.replace(p.with_suffix('.tmp'),p)
    return p

def run(phase):
    seed=cfg['seed']+phase
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    dev='cuda';print('start',phase,time.ctime(),torch.cuda.get_device_name(),torch.__version__)
    train,meta=data('train',dev)
    check,v=data('dev',dev)
    if phase==2:
        extra,z=data('aggregate',dev)
        train=[torch.cat([a,b],0) for a,b in zip(train,extra)]
        meta+=z
    assert len(set(t['seed'] for t in meta+v))==len(meta)+len(v)
    (P/f'phase{phase}_data.json').write_text(json.dumps(dict(train=meta,dev=v),indent=2)+'\n')
    net=Lower().to(dev)
    if phase==2:
        net.load_state_dict(torch.load(P/'initial.pt',weights_only=True,map_location='cpu')['model'])
    epochs=cfg['epochs_per_phase']
    lr=cfg[f'phase{phase}_lr']
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.04*lr)
    best=None
    with (P/f'phase{phase}.csv').open('x',newline='')as f:
        out=None
        for ep in range(epochs+1):
            if ep:
                net.train()
                for chunk in torch.randperm(len(train[0])).split(cfg['batch_episodes']):
                    b=[x.index_select(0,chunk.to(dev)) for x in train]
                    loss,*_=objective(net,b)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
                    opt.step()
                scheduler.step()
            r=dict(epoch=ep,lr=opt.param_groups[0]['lr'])
            for name,b in [('train',train),('dev',check)]:
                r.update({name+'_'+k:v for k,v in score(net,b).items()})
            assert np.isfinite(list(r.values())).all() and r['dev_neutral']==0
            if ep%cfg['save_every']==0:
                p=save(phase,ep,net,opt,scheduler,r,seed)
                print(time.ctime(),p.name,'score',round(r['dev_score'],6),'common max',round(r['dev_common_max'],6),'nonzero pass',round(r['dev_common_pass'],4))
                if ep>0 and (best is None or r['dev_score']<best['dev_score']):
                    best=dict(**r,checkpoint=p.name,sha256=sha(p),phase=phase)
            if out is None:
                out=csv.DictWriter(f,fieldnames=r.keys());out.writeheader()
            out.writerow(r);f.flush()
    name='initial' if phase==1 else 'selected'
    shutil.copyfile(P/best['checkpoint'],P/f'{name}.tmp')
    os.replace(P/f'{name}.tmp',P/f'{name}.pt')
    (P/f'{name}.json').write_text(json.dumps(best,indent=2)+'\n')
    print('FROZEN',name,best)
if __name__=='__main__':
    phase=int(sys.argv[1]);assert phase in (1,2)
    run(phase)
