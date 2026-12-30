"""Summarize the read-only hidden-state replay."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys


def aggregate(folder,src,dest,label,keys):
    groups=defaultdict(list)
    with (folder/src).open() as f:
        for r in csv.DictReader(f):
            groups[int(r['gap']),r[label]].append(r)
    result={}
    for (gap,name),rows in groups.items():
        stats={k:mean(float(r[k]) for r in rows) if rows[0][k] else None for k in keys}
        if label=='policy':
            stats['terminal_rel']=mean(float(r['output_rel']) for r in rows if r['layer']=='30')
        result[gap,name]=stats
    with (folder/dest).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['gap',label,*next(iter(result.values()))])
        writer.writeheader()
        for (gap,name),stats in sorted(result.items()):
            writer.writerow({'gap':gap,label:name,**stats})
    return result


def chart(folder):
    tables=defaultdict(list)
    with (folder/'layers.csv').open() as f:
        for row in csv.DictReader(f):
            if row['gap']=='4':
                tables[row['policy'],int(row['layer'])].append(float(row['output_rel'])*100)
    curves=[('cumulative','Cumulative residual','#51647d'),
            ('current_gates','Current gates','#b64f21'),
            ('refresh_cross','Refresh cross-attn','#00746b'),
            ('refresh_ffn','Refresh FFN','#365cbb'),
            ('refresh_both','Refresh both','#823e95')]
    ceiling=max(1,max(mean(v) for v in tables.values())*1.05)
    x=lambda i:66+30*(i-1)
    y=lambda v:280-210*v/ceiling
    out=['<svg viewBox="0 0 990 335" style="width:100%" role="img" aria-label="Gap four hidden state errors">']
    for i in range(5):
        v=ceiling*i/4
        out.append(f'<text x="58" y="{y(v)+5}" text-anchor="end">{v:.1f}%</text>'
                   f'<path d="M66 {y(v)}h870" stroke="#d6e3ea"/>')
    for i in (1,5,10,15,20,25,30):
        out.append(f'<text x="{x(i)}" y="300" text-anchor="middle">{i}</text>')
    for j,(key,name,color) in enumerate(curves):
        pts=' '.join(f'{x(i)},{y(mean(tables[key,i])):.3f}' for i in range(1,31))
        out.append(f'<text x="{24+197*j}" y="27" fill="{color}">{name}</text>'
                   f'<polyline points="{pts}" stroke="{color}" stroke-width="3" fill="none"/>')
    return ''.join(out)+'<text x="500" y="326" text-anchor="middle">Transformer layer</text></svg>'


def summarize(folder):
    components=aggregate(folder,'components.csv','drift_summary.csv','component',
                         ['mae','drift','median_rel','p90_rel','below_10','block_share'])
    paths=aggregate(folder,'layers.csv','summary.csv','policy',
                    ['input_rel','output_rel','k_rel','v_rel','attention_rel','attention_mae'])
    gaps=sorted({g for g,n in paths})
    html=['''<!doctype html><meta charset="utf-8"><title>Horse · Residual replay</title>
<style>body{max-width:1040px;margin:40px auto;padding:16px;font:16px system-ui;color:#16324c}
td,th{padding:8px 14px;text-align:right;border-bottom:1px solid #dae5ee}
td:first-child{text-align:left}th{background:#f1f5f8}h2{margin-top:32px}</style>
<h1>How accurately can skipped tokens advance?</h1>
<p>Horse · Seed 42 · Starting steps 15, 20 and 25 · Columns give elapsed denoising steps.
Raw attention includes its output projection. Cross-attention has no separate gate.</p>''']

    def table(title,desc,data,metric):
        html.append('<h2>'+title+'</h2><p>'+desc+'</p><table><tr><th>Measure</th>'+
                    ''.join(f'<th>Gap {g}</th>' for g in gaps)+'</tr>')
        for name in dict.fromkeys(n for g,n in data):
            if data[gaps[0],name][metric] is None:
                continue
            html.append('<tr><td>'+name+'</td>'+''.join(
                f'<td>{data[g,name][metric]:.2%}</td>' for g in gaps)+'</tr>')
        html.append('</table>')

    table('Relative L1 change','Averages over layers and CFG branches. Regated compares both raw outputs under the current gate.',components,'drift')
    table('Contributions to block update drift','Signed projection onto the change in the block update. Rounding and cancellation can affect the sum.',components,'block_share')
    html.append('<h2>Skipped hidden-state error at gap 4</h2>'+chart(folder))
    table('Final hidden-state error','Relative L1 at the output of layer 30 on skipped tokens. Lower is better.',paths,'terminal_rel')
    table('Attention error on fresh queries','25% of KV replaced. The same 512 queries stay fresh. Oracle SA uses the true current self-attention update, unavailable during skipping.',paths,'attention_rel')
    html.append('<p>Diagnostic replays only. These errors are not generation speed or video quality measurements.</p>')
    (folder/'report.html').write_text(''.join(html),encoding='utf-8')
    return paths,components


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
