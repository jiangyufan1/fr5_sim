from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
O=Path(__file__).resolve().parent
data=np.load(O/'force_traces.npz')
t=data['time_ms']
r=list(csv.DictReader((O/'response.csv').open()))
def field(mode,k):return np.array([float(a[k]) for a in r if a['mode']==mode])
font=FontProperties(family=['Noto Sans CJK SC','SimHei','DejaVu Sans'])
navy='#152f45';gray='#53687a';jade='#007f78';red='#cc502d';blue='#2259aa';gold='#dd8116'
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':12,'text.color':navy,
                     'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#cbd8e0','xtick.major.size':0,'ytick.major.size':0})
def curves(key):
    return np.stack([(data[f'{i:02}_{key}']-data[f'{i:02}_ref'])*1000 for i in range(1,9)])
fig=plt.figure(figsize=(14,9.1),facecolor='white')
grid=fig.add_gridspec(2,2,left=.076,right=.972,top=.803,bottom=.124,wspace=.21,hspace=.51,height_ratios=[1.08,1])
fig.text(.047,.944,'V16-A   |   微动作的夹力响应与重放误差',fontsize=22,weight='bold')
fig.text(.049,.892,'Isaac Sim 整臂    /    8 个恒载侧夹场景    /    六腱同向 25 ms，随后保持 525 ms    /    夹力差相对同状态零动作',color=gray,fontsize=13)
def style(ax,title,unit):
    ax.set_title(title,loc='left',fontsize=15,pad=14,weight='bold')
    ax.set_ylabel(unit,labelpad=8)
    ax.grid(axis='y',color='#e6edf0',lw=.9)
    ax.set_axisbelow(True)
for j,amp in enumerate([25,50]):
    ax=fig.add_subplot(grid[0,j])
    style(ax,f'{chr(65+j)}   满速的 {amp}%', '单侧夹力差  (mN)')
    ax.axvspan(0,25,color='#e2eaf3');ax.axvspan(450,550,color='#eef4e8')
    for y in (-10,10):ax.axhline(y,color='#8597a5',ls='--',lw=1)
    ax.axhline(0,color=navy,lw=1,alpha=.8)
    for v,c in [('p',red),('m',jade)]:
        sub=curves(v+str(amp))
        ts=t.reshape(-1,4).mean(1);d=sub.reshape(8,-1,4).mean(2)
        ax.fill_between(ts,d.min(0),d.max(0),color=c,alpha=.20,linewidth=0)
        ax.plot(ts,d.mean(0),color=c,lw=2)
        ax.scatter([25],[sub[:,240].mean()],s=35,zorder=4,color=c,edgecolors='white')
        end=field(v+str(amp),'dG_net_N').mean()*1e3
        ax.text(554,end,f'{end:+.1f}',color=c,va='center',size=12)
    ax.set_xticks([0,25,100,200,300,400,500]);ax.set_xlim(-22,615);ax.set_ylim(-65,65)
    ax.set_xlabel('动作开始后  (ms)')
    ax.set_yticks([-60,-40,-20,0,20,40,60])
    ax.text(.03,.90,'微紧',transform=ax.transAxes,color=red,size=12)
    ax.text(.03,.045,'微松',transform=ax.transAxes,color=jade,size=12)
ax=fig.add_subplot(grid[1,0]);style(ax,'C   动作刚结束时与末窗的差别','双向中较小的净变化  (mN)')
for i,amp in enumerate([25,50]):
    for j,k in enumerate(['dG_block1_N','dG_25ms_N','dG_net_N']):
        val=np.minimum(-field(f'm{amp}',k),field(f'p{amp}',k))*1e3
        off=(i-.5)*.36+j
        c=[blue,jade][i]
        ax.bar(off,val.mean(),color=c,width=.30,label=f'{amp}%' if j==0 else None,alpha=.83,zorder=2)
        ax.scatter(off+np.linspace(-.09,.09,len(val)),val,edgecolors=c,facecolors='white',s=18,lw=.9,zorder=3)
        ax.text(off,val.max()+2.3,f'{val.mean():.1f}',ha='center',size=11,color=c)
ax.axhline(10,color=navy,lw=1,ls='--');ax.legend(loc='upper left',frameon=False,ncol=2)
ax.set_ylim(0,65);ax.set_xticks([0,1,2],['首周期均值','25 ms 瞬时','末 100 ms 均值'])
ax=fig.add_subplot(grid[1,1]);style(ax,'D   同一保持指令，直接写回状态后的误差','夹力绝对误差峰值  (mN)')
mx=np.max(np.abs(curves('restore')),axis=1)
ax.axhline(5,color=navy,ls='--',lw=1);ax.text(3.8,5.38,'重放上限 5 mN',ha='center',size=11)
for j,v in enumerate(mx):
    c=gold if v>5 else blue
    ax.bar(j,v,width=.64,color=c,zorder=3)
    ax.text(j,v+.32,('0' if v==0 else '<0.01' if v<.01 else f'{v:.2f}'),ha='center',color=c,fontsize=10)
ax.set_ylim(0,10.9);ax.set_xticks(range(8),[f'{s}\n{g} g' for s,g in zip(['圆','方','六棱','杯']*2,[35,35,35,12,60,60,60,50])])
fig.text(.048,.047,'A、B    实线为 480 Hz 样本均值，色带为场景范围，虚线为 ±10 mN。   C    圆点为各场景。   D    从头重演的 8 例峰值均为零。',color=gray,fontsize=11)
fig.savefig(O/'response.png',dpi=156)
