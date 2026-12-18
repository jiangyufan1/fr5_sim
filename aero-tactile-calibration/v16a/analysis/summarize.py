"""Print counts with one case as one unit, plus ranges for manual review."""
from pathlib import Path
import csv, numpy as np,json,sys
O=Path(__file__).resolve().parent
def rows(stem):return list(csv.DictReader((O/f'{stem}.csv').open()))
def arr(r,key):return np.array([float(x[key]) for x in r])
def stat(r,key):
    a=arr(r,key)
    return [float(v) for v in (a.mean(),a.min(),a.max())]
def counts(r,keys):return {k:sum(x[k]=='True' for x in r) for k in keys.split()}
if __name__=='__main__':
    R=rows('response');C=rows('criteria');F=rows('frames');Y=rows('replay')
    stats={}
    for key in ['ref','repeat','restore','m25','p25','m50','p50','mp','pm']:
        r=[x for x in R if x['mode']==key]
        if not r:continue
        keys='dc_um tendon_25ms_um tendon_net_um G_pre_N G_end_N P_end_N dG_net_N dG_pre_N dG_25ms_N dG_block1_N dG_net_max_N Smax_40Hz_N_s Smax_480Hz_N_s'
        if key in ['m25','p25','m50','p50'] and all(x['settled_010_ms'] for x in r):keys+=' settled_010_ms'
        stats[key]={'n':len(r),**counts(r,'prefix_equal state_equal history_equal rng_equal valid five clipped'),**{k:stat(r,k) for k in keys.split()}}
        print(key, 'n',len(r),*[f'{x}={stats[key][x][0]:.6f}' for x in 'G_end_N dG_net_N dG_block1_N dG_25ms_N tendon_net_um'.split()])
    for speed in ['0.25','0.5']:
        c=[x for x in C if x['speed']==speed]
        if not c:continue
        stats[speed]={'n':len(c),**counts(c,'replayable physical motion net_only_010 fast_010 block1_010 pass_005 pass_010 pass_020'),**{k:stat(c,k)for k in ['gap_min_N','change_pre_min_N']}}
        print(speed,stats[speed])
    stats['frames']={k:stat(F,k)for k in 'G_error_N reaction_N pad_N fz_N det reconstruct last_only_N five_min_N max_drift_mm max_angle_deg'.split()}
    stats['replay']={tag:counts([x for x in Y if x['mode']==tag],'pass_replay exact_trace') for tag in ['repeat','restore']}
    stats['checks']=counts(R,'prefix_equal state_equal history_equal rng_equal valid five clipped')
    print('checks',stats['checks'])
    if '--read-only' not in sys.argv: (O/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
