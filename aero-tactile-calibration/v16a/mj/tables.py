"""Describe signed responses and omitted-memory diagnostics for the fixed panel."""
import csv
import numpy as np
from pathlib import Path

def read(key):
    with open(Path(__file__).parent/'audit'/(key+'.csv')) as f:
        return list(csv.DictReader(f))

def describe(x,col):
    a=np.array([float(row[col]) for row in x])
    return f'{a.min():.6f} / {a.mean():.6f} / {a.max():.6f}'

rows=read('actions')
for name in ('lo50','lo25','continuous','hi25','hi50'):
    x=[r for r in rows if r['name']==name]
    print(name, 'N=',len(x),'clipped',sum(r['clipped']=='True' for r in x))
    for col in ('dc_um','tendon_25ms_um','tendon_end_um','tendon_net_um','G_pre_N','G_end_N',
                'dG_net_N','dG_25ms_N','P_end_N','dP_net_N','contact_min_N','Smax_peak_Ns'):
        print(col,describe(x,col))
    if name!='continuous': print('settled_010_ms',describe(x,'settled_010_ms'))
for col in ('dG_pre_N','contact_min_N','contact_min_sub_N','interface_min_N','shift_max_mm','peak_N'):
    print('ALL',col,describe(rows,col))
x=[r for r in read('replay') if r['test']=='nohist']
for col in ['max_G_N','max_P_N','max_shear_N','max_xyz_mm','dG_end_N']:
    print('nohist',col,describe(x,col),'abs>0.005',sum(abs(float(r[col]))>.005 for r in x))
print('nohist: G error per scene', [(r['id'],round(float(r['max_G_N']),6)) for r in x])
p=read('pairs')
for speed in ('0.25','0.5'):
    u=[row for row in p if row['speed']==speed]
    print('passes',speed,[(c,sum(r[c]=='True' for r in u)) for c in ['pass_005','pass_010','pass_020','fast_010']])
