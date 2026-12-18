"""Lower skill only: causal 40 Hz pad observations and a signed common request."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from pathlib import Path
import sys
SRC=Path(__file__).resolve().parents[2]/'source/FR5_Aero/rl'
sys.path.insert(0,str(SRC))
from foundation_world import BASIS
import control as C

VERSION='conditional_7d_lower_v16b_1'
def features(tax,tip,cmd,goal):
    # Inputs have leading time dimension. No object-derived features.
    t=np.asarray(tax,dtype=np.float32)
    n=len(t)
    if t.shape!=(n,5,10,6,3) or tip.shape!=(n,5,7) or cmd.shape!=(n,7):raise ValueError('shape')
    R=Rotation.from_quat(tip[...,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(n,5,3,3)@BASIS.T
    xz=np.concatenate([R[...,0],R[...,2]],axis=-1)
    f=t[...,2].clip(0)
    p=f.sum((2,3))
    center=f.sum(-1)@np.linspace(-1.,1.,10)/(p+.000001)
    xy=t[...,:2].sum((2,3))
    nominal=np.array([.5,.5,.5,.5,2.])
    relative=p/nominal
    balance=relative/np.maximum(relative[:,:4].mean(1,keepdims=True),.05)-1.
    joint=((cmd-goal)*C.SIGN/C.NORM).clip(-1,1)
    pos=np.zeros((n,5,3))
    pos[:,:4,0]=joint[:,:4];pos[:,4,:]=joint[:,4:]
    aux=np.concatenate([xz,xy,relative[...,None],balance[...,None],center[...,None],pos],-1).astype(np.float32)
    return np.arcsinh(t/.05).astype(np.float32),aux

class Lower(nn.Module):
    """State-dependent slopes for positive and negative commands. No velocity bias at rest."""
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,3,stride=2,padding=1),
                               nn.SiLU(),nn.Flatten(),nn.Linear(8*5*3,16),nn.SiLU())
        self.identity=nn.Parameter(.1*torch.randn(5,6))
        self.embed=nn.Sequential(nn.Linear(16+14+6,32),nn.SiLU())
        self.cross=nn.MultiheadAttention(32,4,batch_first=True)
        self.fuse=nn.Sequential(nn.Linear(32*5,48),nn.SiLU())
        self.mem=nn.GRU(48,32,batch_first=True)
        self.common=nn.Sequential(nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(32+32+14,32),nn.SiLU(),nn.Linear(32,2*k))for k in [1,1,1,1,3]])
    def forward(self,t,aux,u,h=None):
        b,l=u.shape
        c=self.cnn(t.reshape(-1,10,6,3).permute(0,3,1,2)).reshape(b*l,5,16)
        a=aux.reshape(b*l,5,14)
        z=self.embed(torch.cat([c,a,self.identity.expand(b*l,-1,-1)],dim=-1))
        z=z+self.cross(z,z,z,need_weights=False)[0]
        r,h=self.mem(self.fuse(z.flatten(1)).reshape(b,l,48),h)
        state=torch.cat([z,a,r.reshape(-1,1,32).expand(-1,5,-1)],-1)
        slopes=torch.cat([head(state[:,k]).reshape(b,l,-1,2) for k,head in enumerate(self.heads)],dim=2)
        # Equal-weight normalized common velocity plus a zero-mean five-finger allocation.
        # Both scalar gains and the relative distribution are learned, including sign.
        zeta=torch.stack([u,u.abs()],-1)
        requested=(self.common(r)*zeta).sum(-1,keepdim=True)
        raw=(slopes*zeta.unsqueeze(2)).sum(-1)
        flex=raw[...,C.CABLE]
        flex=flex-flex.mean(-1,keepdim=True)+requested
        out=torch.cat([flex[...,:4],raw[...,4:5],flex[...,4:]],-1)
        return out,h

class Policy:
    def __init__(self,path):
        z=torch.load(path,map_location='cpu',weights_only=True)
        if z['version']!=VERSION:raise ValueError(z['version'])
        self.net=Lower()
        self.net.load_state_dict(z['model'])
        self.net.eval().requires_grad_(False)
        self.reset()
    def reset(self):
        self.h=None
        self.last_raw=None
    @torch.inference_mode()
    def step(self,taxel,tip,cmd,goal,u):
        if not np.isfinite(u) or abs(u)>1.:raise ValueError('request')
        t,a=features(np.asarray(taxel)[None],np.asarray(tip)[None],np.asarray(cmd)[None],np.asarray(goal))
        out,self.h=self.net(torch.from_numpy(t)[None],torch.from_numpy(a)[None],torch.tensor([[u]],dtype=torch.float32),self.h)
        self.last_raw=out[0,0].numpy().astype(float)
        return self.last_raw.clip(-1,1)
