import csv
from pathlib import Path
from statistics import mean
import sys

import numpy as np


def aggregate(folder, filename, group, keys):
    with (folder/(filename+'.csv')).open() as fp:
        rows = list(csv.DictReader(fp))
    gaps = sorted({int(r['gap']) for r in rows})
    groups = sorted({r[group] for r in rows},key=int if group=='layer' else str)
    results = []
    for gap in gaps:
        for value in groups:
            selected = [r for r in rows if r[group]==value and int(r['gap'])==gap]
            results.append({'gap':gap,group:value,**{
                key:mean(float(r[key]) for r in selected) for key in keys}})
    dest = 'summary' if group=='policy' else 'rank_summary'
    with (folder/(dest+'.csv')).open('w',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


def heatmap(values):
    x = values.reshape(21,30,52)[10]
    a,b = np.percentile(x,[2,98])
    colors = np.clip((x-a)/max(b-a,1e-12),0,1)
    svg = ['<svg viewBox="0 0 52 30" shape-rendering="crispEdges">']
    for (y,x),v in np.ndenumerate(colors):
        rgb = np.array([25,49,85])*(1-v)+np.array([255,189,54])*v
        color = '#%02x%02x%02x'%tuple(rgb.astype(int))
        svg.append(f'<rect x="{x}" y="{y}" width="1" height="1" fill="{color}"/>')
    return ''.join(svg)+f'</svg><small>{a:.3g} to {b:.3g}</small>'


def summarize(folder):
    rows = aggregate(folder,'layers','policy',
                     ('attention_rel','attention_mae','incoming_mass','source_cfg','fresh_check'))
    ranks = aggregate(folder,'correlations','layer',
                      ('v_vs_influence','old_v_vs_influence','old_vs_current_v',
                       'layer15_vs_layer','consensus_vs_layer'))
    html = ['''<!doctype html><meta charset="utf-8"><title>Horse · V norm</title>
<style>body{font:16px system-ui;color:#183155;max-width:1180px;margin:32px auto;padding:14px}
td,th{padding:7px 13px;text-align:right;border-bottom:1px solid #ddd}
td:first-child{text-align:left}section{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}
svg{width:100%}small{color:#425675}</style>
<h1>Does V norm identify safe KV reuse?</h1>
<p>Horse · Seed 42 · 25% of KV replaced · 512 common queries · Lower attention error is better.
Each row names the tokens whose KV was replaced. Current scores use dense information.</p>''']
    gaps = sorted({r['gap'] for r in rows})
    for title, data in [('Relative attention error',rows),('Mean source CFG error',rows),
                        ('Spearman rank correlation',ranks)]:
        html.append('<h2>'+title+'</h2><table><tr><th>Gap in steps</th>'+''.join(
            f'<th>{gap}</th>' for gap in gaps)+'</tr>')
        if data is rows:
            key = 'attention_rel' if title.startswith('Relative') else 'source_cfg'
            for policy in dict.fromkeys(x['policy'] for x in rows):
                vals = [r[key] for r in rows if r['policy']==policy]
                fmt = '.2%' if key=='attention_rel' else '.4f'
                html.append('<tr><td>'+policy+'</td>'+''.join(
                    '<td>'+format(x,fmt)+'</td>' for x in vals)+'</tr>')
        else:
            for key in list(ranks[0])[2:]:
                vals = [mean(r[key] for r in ranks if r['gap']==gap) for gap in gaps]
                html.append('<tr><td>'+key+'</td>'+''.join(
                    f'<td>{x:.3f}</td>' for x in vals)+'</tr>')
        html.append('</table>')
    html.append('<h2>Step 20 to 24 · Conditional branch · Slice 11</h2>'
                '<p>Blue is low and gold is high. Each map uses its own 2nd to 98th percentile range.</p>')
    for i in (1,15,30):
        html.append(f'<h3>Layer {i}</h3><section>')
        with np.load(folder/f'maps_layer{i}.npz') as z:
            for key,title in zip(('old_v','current_v','influence','history_cfg','actual_cfg'),
                                  ('V norm at 20','V norm at 24','Attention received','CFG 19 to 20','CFG 20 to 24')):
                html.append('<div>'+title+heatmap(z[key])+'</div>')
        html.append('</section>')
    (folder/'report.html').write_text(''.join(html),encoding='utf-8')
    return rows


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
