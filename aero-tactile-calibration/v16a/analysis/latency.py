"""Post-hoc diagnostics of response timing, separate from the preregistered last-window test."""
from measure import O,table
import numpy as np, csv
def main():
    data=np.load(O/'force_traces.npz')
    rows=list(csv.DictReader((O/'response.csv').open()))
    lag=[]; second=[]
    for x in rows:
        tag=x['mode']; k=int(x['i'])
        if tag not in ['m25','m50','p25','p50','mp','pm']:continue
        delta=(data[f'{k:02}_{tag}'][192:]-data[f'{k:02}_ref'][192:])*1000
        blocks=delta.reshape(-1,48).mean(1)
        assert abs(blocks[0]/1e3-float(x['dG_block1_N']))<1e-12
        d=np.sign(float(x['value']))
        eligible=d*blocks>10
        tail=np.flatnonzero(np.logical_and.accumulate(eligible[::-1])[::-1])
        r=dict(i=k,mode=tag,first_block_mN=blocks[0],second_block_mN=blocks[1],final_block_mN=blocks[-1],
               first_qualifying_end_ms=(np.flatnonzero(eligible)[0]+1)*25 if eligible.any() else None,
               all_following_end_ms=(tail[0]+1)*25 if len(tail) else None,min_last4_signed_mN=min(blocks[-4:]*d),
               peak_positive_mN=max(delta),peak_negative_mN=min(delta),last100_mN=blocks[-4:].mean(),
               last100_abs_max_mN=abs(delta[-192:]).max(),first_peak_time_ms=np.argmax(abs(delta))/1.92,
               wrong_way_lines=','.join(str(i+1) for i in range(6) if float(x[f'net{i}_um'])*d<0))
        assert abs(r['last100_mN']/1e3-float(x['dG_net_N']))<1e-12
        lag.append(r)
        second.append({**x,**{f'win{(i+1)*25}_mN':v for i,v in enumerate(blocks)}})
    if lag:
        table('latency',lag);table('blocks',second)
    for t in ['m25','p25','m50','p50','mp','pm']:
        s=[x for x in lag if x['mode']==t]
        if s:print(t,'time until all following blocks >10 mN', [x['all_following_end_ms'] for x in s],'net opposite lines',set(x['wrong_way_lines'] for x in s),'max last100_mN',max(abs(x['last100_mN'])for x in s))
if __name__=='__main__':main()
