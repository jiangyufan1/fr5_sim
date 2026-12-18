"""Scenario definition and training demonstrations, isolated from deployment."""
import numpy as np
from v5_cases import Case
import control as C
def scenario(stage,i):
    kind=['round','box','hex','cup'][(i-1)%4]
    seed=dict(train=1611000,dev=1612000,aggregate=1613000,test=1614000,stress=1615000)[stage]+i
    rnd=np.random.default_rng(seed)
    mass=float(rnd.integers(14 if kind=='cup' else 31,82))
    mu=float(rnd.uniform(.56,.83))
    dx,dy=rnd.uniform(-.44,.44,2);yaw=float(rnd.uniform(-.85,.85))
    preload=float(rnd.uniform(.038,.126))
    if stage=='test':
        mass=[37.,41.,44.,16.,67.,70.,64.,56.][i-1]
        mu=[.69,.73,.64,.65,.68,.62,.75,.71][i-1]
        preload=[.054,.080,.063,.066,.096,.085,.115,.104][i-1]
    if stage=='stress':
        mass=float(rnd.integers(20 if kind=='cup' else 38,81))
        preload=.075
    c=Case('v16b',i,seed,kind,mass,mu,mu-.1,0.,0.,float(dx),float(dy),yaw)
    return c,preload
def schedule(stage,tag,seed):
    if stage=='test':
        u=np.zeros(22)
        if tag=='mix':u[:3]=-.25;u[8:11]=.25
        elif tag in ['mp','pm']:u[:2]=[-.5,.5] if tag=='mp' else [.5,-.5]
        elif tag not in ['ref','repeat']:u[0]=dict(m25=-.25,p25=.25,m50=-.50,p50=.50)[tag]
        return u
    if stage=='stress':
        u=np.zeros(64);u[0:3]=-.25;u[12:15]=.25;u[22:24]=.5;u[46:48]=-.5
        return u
    rnd=np.random.default_rng(seed+100000)
    seq=[[-.25,-.25,-.25,0,0,.25,.25,.25],[.5,0,0,0,-.5,0,0,0],[-.5,.5,0,0,.5,-.5,0,0],[-.25,0,0,.25,0,.5,0,-.5]]
    for j in range(4):
        v=rnd.uniform(.06,.5,4)*rnd.choice([-1.,1.],size=4)
        if j%2==0:v=rnd.choice([-.5,-.25,.25,.5],size=4)
        seq.append(list(rnd.permutation(np.r_[v,-v])))
    return np.asarray([np.array(seq[k])*rnd.choice([-1,1]) for k in rnd.permutation(len(seq))]).ravel()
def demo(tax,u):
    # Only causal measured pad forces. Equal normalized mean request, distributed by imbalance.
    n=tax[...,2].clip(0).sum((1,2))
    m=n[:4].mean()+1e-6
    deficit=np.clip((m-n[:4])/m,-.55,.55)
    side=np.clip((n[3]-n[0])/m,-.65,.65)
    thumb=np.clip((4*m-n[4])/(4*m),-.55,.55)
    t=tax[4,...,2].clip(0); center=(t.sum(1)@np.linspace(-1,1,10))/(t.sum()+1.e-6)
    diff=np.r_[.54*deficit,.25*thumb-.17*center,.25*thumb+.17*center]
    d=u+abs(u)*(diff-diff.mean())
    return np.r_[d[:4],.10*abs(u)*side,d[4:]]
