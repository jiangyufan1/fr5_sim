"""Two prescribed extreme contact regimes, reported separately from archived paths."""
from common import *
from bench import foundation, step, UP, T, MAT, D, AREA
N=96
def run(regime):
    speed=.003 if regime=='stick' else .060
    v=np.array([speed,0.])
    follow=v if regime=='slide' else 0*v
    sim=foundation()
    for t in range(1,T+1):
        step(sim,UP,t*DT*v,v)
    stamp=T if regime=='stick' else -T
    assert np.all(sim._history[...,6]==stamp)
    arr={'history':sim._history.copy(),'tick':np.array(sim._tick)}
    local={}
    for mode in ['continuous','full','clear_history','clear_tick']:
        other=sim if mode=='continuous' else foundation()
        if mode in ('full','clear_tick'):
            other._history[:]=arr['history']
        if mode in ('full','clear_history'):
            other._tick=int(arr['tick'])
        raw=[]; slide=[]
        for j in range(1,N+1):
            raw.append(step(other,UP,(T*v+j*follow)*DT,follow)[2].copy())
            slide.append(other.sliding_sites)
        arr[mode]=np.stack(raw)
        arr[mode+'_sliding']=np.array(slide)
        local[mode]=arr[mode].sum((2,3))
        if mode=='full':
            assert np.array_equal(other._history,sim._history) and other._tick==sim._tick
            assert np.array_equal(arr[mode],arr['continuous'])
    baseline=local['continuous']
    target=MAT.kt*speed*T*DT if regime=='stick' else MAT.dynamic*MAT.kn*D
    assert maxabs(baseline[...,0]-target*AREA)<1e-9
    assert np.all(arr['continuous_sliding']==(0 if regime=='stick' else 5*160*96))
    np.savez_compressed(HERE/(regime+'.npz'),**arr)
    rows=[]
    for mode in ['full','clear_history','clear_tick']:
        e=np.linalg.norm((local[mode]-baseline)[...,:2],axis=-1).max(axis=1)
        rows.append(dict(regime=regime,mode=mode,peak_N=maxabs(e),end_N=float(e[-1]),
                         substeps_over_1e_minus_9_N=int(np.count_nonzero(e>1e-9))))
    return rows
if __name__=='__main__':
    rows=run('stick')+run('slide')
    save_csv('regimes.csv',rows)
    report('regimes.json',rows)
