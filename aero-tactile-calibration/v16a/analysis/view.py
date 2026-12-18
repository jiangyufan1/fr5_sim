"""Offline, no external resource. Choose any of the eight matched subjects."""
from measure import O
import csv, numpy as np
def data(stem):return list(csv.DictReader((O/f'{stem}.csv').open()))
a=np.load(O/'force_traces.npz')
r=data('response'); f=data('frames'); p=data('replay')
name={'round':'圆柱','box':'方柱','hex':'六棱柱','cup':'薄壁杯'}
def title(i):
    item=next(x for x in f if int(x['i'])==i)
    return f'{name[item["shape"]]} {int(float(item["g"]))} g'
def axis(t,b):return (62+(t+30)*1.375,145-1.32*b)
palette=dict(m25='#047d78',m50='#047d78',p25='#c94b28',p50='#c94b28',mp='#047d78',pm='#c94b28',restore='#7348af')
def diagram(i,keys,cap,leg):
    svg=['<svg viewBox="0 0 920 306" role="img" aria-label="'+cap+'">']
    def text(x,y,label):svg.append(f'<text x="{x}" y="{y}" fill="#526777" text-anchor="middle">{label}</text>')
    def line(x,y,xx,yy,c,dash='none'):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{c}" stroke-dasharray="{dash}"/>')
    for u,v,c in [(0,25,'#e8eff7'),(450,550,'#ecf4e5')]:
        svg.append(f'<rect x="{axis(u,0)[0]}" y="10" width="{(v-u)*1.375}" height="266" fill="{c}"/>')
    for b in [-100,-50,0,50,100]:
        x,y=axis(-30,b);line(x,y,axis(550,b)[0],y,'#d7e0e8' if b else '#718392');text(30,y+5,b)
    for t in [0,25,100,200,300,400,500,550]:
        x,y=axis(t,0);text(x,296,t)
    for b in [-10,10]:
        x,y=axis(-30,b);line(x,y,axis(550,b)[0],y,'#9eacbc','4 5')
    for tag in keys:
        d=1000*(a[f'{i:02}_{tag}']-a[f'{i:02}_ref'])
        t=a['time_ms']
        if tag!='restore':
            d=d.reshape(-1,4).mean(1);t=t.reshape(-1,4).mean(1)
        pts=' '.join('%.2f,%.2f'%axis(tt,v) for tt,v in zip(t,d) if tt>=-30)
        dash='6 4' if tag.endswith('25') else 'none'
        assert abs(d).max()<=105
        svg.append(f'<polyline points="{pts}" stroke="{palette[tag]}" stroke-width="2.2" fill="none" stroke-dasharray="{dash}"/>')
    return '<article><h3>'+cap+'</h3><small>'+leg+'</small>'+''.join(svg)+'</svg><small>横轴为动作后时间（ms），纵轴为相对保持的夹力差（mN）。灰色虚线为 ±10 mN，绿色底纹为末 100 ms。</small></article>'
def page(i):
    pick=lambda rows,tag:next(x for x in rows if int(x['i'])==i and x['mode']==tag)
    b=pick(f,'ref')
    h=pick(p,'restore')
    o=np.load(O/f'observations/{i:02}.npz')
    sensors=o['sensor_xz_world'][103].reshape(5,6)
    head=f'<h2>{i:02}　{title(i)}</h2><p>动作前单侧夹力 <b>{float(b["G_before_N"]):.4f} N</b>　界面总压力 <b>{float(b["P_before_N"]):.4f} N</b>　竖直总支撑 <b>{float(b["Fz_before_N"]):.4f} N</b></p>'
    tab='<article><h3>动作结果</h3><div><table><tr><th>请求</th><th>目标 μm</th><th>腱路 μm</th><th>首周期 mN</th><th>25 ms 时 mN</th><th>末窗 mN</th><th>夹力 N</th><th>五指</th></tr>'
    for tag,label in [('m50','−0.50'),('m25','−0.25'),('ref','保持'),('p25','+0.25'),('p50','+0.50'),('mp','先松后紧'),('pm','先紧后松')]:
        x=pick(r,tag)
        y=lambda key:float(x[key])
        tab+=f'<tr><th>{label}</th><td>{y("dc_um"):+.2f}</td><td>{y("tendon_net_um"):+.2f}</td>'
        for k in ('dG_block1_N','dG_25ms_N','dG_net_N'):tab+=f'<td>{1000*y(k):+.2f}</td>'
        tab+=f'<td>{y("G_end_N"):.4f}</td><td>{"持续" if x["five"]=="True" else "中断"}</td></tr>'
    tab+='</table></div><small>目标为首步六腱平均收紧位移，腱路为末窗相对保持的平均实际缩短量。正号代表收紧。三列 mN 是相对保持的夹力差，夹力 N 是末窗单侧绝对值。</small></article>'
    angles='<article><h3>分支前最后一次触觉采样的传感器朝向</h3><div><table><tr><th>传感器</th><th>局部 +X 在世界系的分量</th><th>局部 +Z 在世界系的分量</th><th>外法向朝上分量</th></tr>'
    for n,x in zip(['食指','中指','无名指','小指','拇指'],sensors):
        fmt=lambda v:'　'.join(f'{q:+.3f}'for q in v)
        angles+=f'<tr><th>{n}</th><td>{fmt(x[:3])}</td><td>{fmt(x[3:])}</td><td>{-x[-1]:+.3f}</td></tr>'
    angles+='</table></div><small>+Z 指向垫内。外法向为 −Z，朝上分量接近 1 表示面朝上，接近 0 表示侧向。还需结合实际受力判断是否承载。</small></article>'
    diag=diagram(i,['m50','p50','m25','p25'],'单步微松、微紧与保持','青色为微松，橙色为微紧。实线为半速，虚线为四分之一速度。保持为水平零线。')
    rev=diagram(i,['restore','mp','pm'],'往返指令与写回误差','青色为先松后紧，橙色为先紧后松。前两步各用半速 25 ms。紫色为写回后保持与不间断保持的逐子步差值。')
    status='通过' if h['pass_replay']=='True' else '超差'
    info=f'<p>从头重演与不间断保持逐值相同。直接写回状态后保持的夹力峰值误差为 <b>{float(h["G_max_N"])*1000:.4f} mN</b>。按 5 mN 门槛判为{status}。</p>'
    return head+diag+tab+rev+info+angles
style="""*{box-sizing:border-box}body{margin:0 auto;max-width:1050px;padding:24px;background:#f3f6f8;color:#172f45;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}h1{margin:0;font-size:30px}h2{margin-bottom:0}p{margin:6px 0 18px}h3{margin:0 0 6px}svg{display:block;width:100%;margin:12px 0}small{color:#465e70;display:block;margin:6px 0}article{border:1px solid #dbe4ea;padding:20px;border-radius:12px;margin:14px 0;background:white}article div{overflow:auto}input{width:1px;height:1px;position:absolute;opacity:0}label{cursor:pointer;display:inline-block;background:#fff;padding:7px 12px;margin:4px;border:1px solid #c7d6e3;border-radius:7px}input:checked+label{color:#fff;background:#155f74}input:focus-visible+label{outline:3px solid #1f8fdb}section{display:none}table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{padding:10px;text-align:right;border-bottom:1px solid #dbe4ea}tr:first-child{background:#eff4f6}th:first-child{text-align:left}a{color:#155f74}"""
idx=range(1,9)
style+=''.join(f'#s{i}:checked~#page{i}'+'{display:block}' for i in idx)
switch=''.join(f'<input type="radio" name="case" id="s{i}" {"checked" if i==1 else ""}><label for="s{i}">{title(i)}</label>' for i in idx)
pages=''.join(f'<section id="page{i}">{page(i)}</section>'for i in idx)
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V16-A 整臂逐场景配对</title><style>{style}</style><body><h1>V16-A　整臂逐场景配对</h1><p>选择一个恒载场景，比较相同预抓历史下的夹力响应。所有分支均采用预定动作，无训练。</p>{switch}{pages}<p><a href="response.csv">逐动作数据</a>　<a href="replay.csv">重放核验</a>　<a href="../README.md">标定报告</a></p></body></html>"""
(O/'index.html').write_text(html)
