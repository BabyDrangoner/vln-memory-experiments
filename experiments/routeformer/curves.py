"""Standalone vector plot of the train_fit objective and the selection panel."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
folder = ROOT / 'results/20261219-routeformer'
runs = json.loads((folder/'history.json').read_text())
choice = json.loads((folder/'selection.json').read_text())['epoch']
assert [e['epoch'] for e in runs] == list(range(1,19))
ink, muted, accent = '#102e42', '#52657a', '#b73a1b'
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="328" viewBox="0 0 1000 328">',
         '<title>RouteFormer training and development replay over 18 epochs</title>',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="system-ui, sans-serif" fill="#102e42">']


def label(x,y,s,size=14,anchor='start',color=muted,weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{s}</text>')


label(24,31,'RouteFormer',21,color=ink,weight=700)
label(976,30,'Selected checkpoint  ·  epoch '+str(choice),15,anchor='end',color=accent,weight=600)
for offset,title,values,ticks,color in [
    (72,'Training loss',[e['losses']['loss'] for e in runs],[.5,.7,.9,1.1],'#455f9f'),
    (566,'Discovery replay SPL (%)',[e['discovery']['spl'] for e in runs],[92.5,92.8,93.1,93.4,93.7],'#007968')]:
    xs = lambda i: offset+(i-1)*404/17
    ys = lambda v: 247-(v-ticks[0])*150/(ticks[-1]-ticks[0])
    label(offset,70,title,16,color=ink,weight=600)
    for tick in ticks:
        y=ys(tick)
        parts.append(f'<path d="M{offset} {y}h404" stroke="#dfe6eb"/>')
        label(offset-11,y+5,str(tick),anchor='end')
    for i in [1,4,7,10,13,16,18]:
        label(xs(i),270,str(i),anchor='middle',color=accent if i==choice else muted)
    label(offset+202,301,'Epoch',anchor='middle')
    x=xs(choice)
    parts.append(f'<path d="M{x} 87V248" stroke="{accent}" stroke-dasharray="4 4"/>')
    points=' '.join(f'{xs(i):.2f},{ys(v):.2f}' for i,v in enumerate(values,1))
    parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>')
    for i,v in enumerate(values,1):
        r,c = (5.5,accent) if i==choice else (3,color)
        parts.append(f'<circle cx="{xs(i)}" cy="{ys(v)}" r="{r}" fill="{c}" stroke="white" stroke-width="1"/>')
parts.append('</g></svg>')
(folder/'curves.svg').write_text('\n'.join(parts)+'\n')
