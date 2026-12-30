"""Summaries of direct and whole-stack effects and held-out correction quality."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys


def read(folder,name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def write(folder,name,rows):
    with (folder/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def groups(rows,keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def average(rows,key):
    return mean(float(r[key]) for r in rows)


def plot(rows,feature):
    # Compare matched scopes by layer at a four-step interval.
    buckets=groups([r for r in rows if r['gap']=='4' and r['feature']==feature],
                   ['scope','layer'])
    series=[]
    for scope,field,color,label in [('local','drift','#24344c','Stale'),
                                   ('local','after_time','#ba501d','Update this block'),
                                   ('stack','after_time','#00766d','Update from block 1')]:
        ys=[100*average(buckets[scope,str(i)],field) for i in range(1,31)]
        series.append((ys,color,label))
    top=max(5,5*(int(max(max(y) for y,_,_ in series)/5)+1))
    x=lambda i:65+28*i
    y=lambda v:246-177*v/top
    svg=['<svg viewBox="0 0 950 300" style="width:100%;max-width:940px" role="img" '
         'aria-label="Layerwise relative '+feature+' error at gap four">',
         f'<text x="16" y="28" font-weight="bold">{feature} error</text>']
    for j in range(5):
        v=j*top/4
        svg.append(f'<path d="M65 {y(v)}h812" stroke="#d7dfe6"/>'
                   f'<text x="58" y="{y(v)+5}" text-anchor="end" font-size="13">{v:g}%</text>')
    for i in (1,5,10,15,20,25,30):
        svg.append(f'<text x="{x(i-1)}" y="268" text-anchor="middle">{i}</text>')
    for j,(ys,color,label) in enumerate(series):
        points=' '.join(f'{x(i)},{y(v):.2f}' for i,v in enumerate(ys))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
                   f'<text x="{180+225*j}" y="28" fill="{color}" font-weight="bold">{label}</text>')
    return ''.join(svg)+'<text x="470" y="294" text-anchor="middle">Transformer layer</text></svg>'


def summarize(folder):
    data=read(folder,'layers')
    effect=read(folder,'effects')
    if not data or not effect:
        raise ValueError("Missing probe rows")
    actions=groups(data,['gap','policy'])
    gaps=sorted({r['gap'] for r in data},key=int)
    policies=list(dict.fromkeys(r['policy'] for r in data))
    summary=[]
    for gap in gaps:
        base=actions[gap,'stale']
        for policy in policies:
            rows=actions[gap,policy]
            row=dict(gap=gap,policy=policy)
            for metric in ('k_rel','v_rel','attention_rel','attention_mae'):
                row[metric]=average(rows,metric)
                denominator=average(base,metric)
                row[metric+'_reduction']=1-row[metric]/denominator if denominator else None
            summary.append(row)
    write(folder,'summary',summary)
    causes=[]
    for (gap,scope,feature),rows in groups(effect,['gap','scope','feature']).items():
        row=dict(gap=gap,scope=scope,feature=feature)
        for k in ('drift','time_only','input_only','after_time','after_input','interaction',
                  'time_share','shared_energy'):
            row[k]=average(rows,k)
        row['time_reduction']=1-row['after_time']/row['drift'] if row['drift'] else None
        causes.append(row)
    write(folder,'attribution',causes)
    html=['''<!doctype html><meta charset="utf-8"><title>Horse · Timestep conditioning</title>
<style>body{max-width:1040px;margin:42px auto;padding:12px;font:16px system-ui;color:#18344a}
td,th{padding:8px 13px;text-align:right;border-bottom:1px solid #dde5ed}
td:first-child{text-align:left}th{background:#f1f5f8}h2{margin-top:36px}</style>
<h1>How much KV drift comes from timestep conditioning?</h1>
<p>Horse · seed 42 · 30 layers · both CFG branches · reference steps 15, 20 and 25.
Columns show denoising steps since refresh.</p>''']

    def table(title,desc,labels,get):
        html.append('<h2>'+title+'</h2><p>'+desc+'</p><table><tr><th>Measurement</th>'+
                    ''.join('<th>'+g+'</th>' for g in gaps)+'</tr>')
        for label in labels:
            html.append('<tr><td>'+label+'</td>')
            for gap in gaps:
                value=get(gap,label)
                html.append('<td>'+('—' if value is None else f'{value:.2%}')+'</td>')
            html.append('</tr>')
        html.append('</table>')

    effects={(r['gap'],r['scope']+' '+r['feature']):r for r in causes}
    labels=['local K','stack K','local V','stack V']
    table('Error removed by updating the timestep',
          'Local changes only the current block’s modulation. Stack changes time from block 1 with the old latent. Negative means worse than stale.',
          labels,lambda g,l:effects[g,l]['time_reduction'])
    html.append('<h2>Four-step gap by layer</h2><p>Relative L1 distance from fresh KV, divided by the old magnitude. Lower is better.</p>')
    html.extend(plot(effect,f) for f in ('K','V'))
    table('Signed contribution to KV change',
          'Symmetric projection onto observed drift, averaged across layers. Input receives the remainder. Opposing effects can move this outside 0–100%.',
          labels,lambda g,l:effects[g,l]['time_share'])
    table('Energy captured by one shared shift',
          'Fraction of squared change captured by the mean delta over all tokens. This is an oracle diagnostic.',
          ['K','V'],lambda g,l:effects[g,'local '+l]['shared_energy'])
    by_policy={(r['gap'],r['policy']):r for r in summary}
    table('Relative attention error',
          '25% of KV replaced, measured on 512 separate queries. Lower is better. Input variants retain old time. Shift variants use fresh samples. The oracle uses all tokens.',
          policies,lambda g,l:by_policy[g,l]['attention_rel'])
    table('Reduction in attention error versus stale KV',
          'Positive values indicate improvement. These are isolated layer tests, not live cache speedups.',
          policies[1:],lambda g,l:by_policy[g,l]['attention_rel_reduction'])
    (folder/'report.html').write_text(''.join(html),encoding='utf-8')
    return summary,causes


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
