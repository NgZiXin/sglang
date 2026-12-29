"""Aggregate across query layers, branches, and the three reference steps."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys


def summarize(folder):
    by_case = defaultdict(list)
    with (folder/'layers.csv').open() as fp:
        for r in csv.DictReader(fp):
            by_case[r['anchor'],r['gap'],r['history'],r['policy']].append(float(r['attention_rel']))
    groups = defaultdict(list)
    with (folder/'correlations.csv').open() as fp:
        for r in csv.DictReader(fp):
            name = r['policy']
            gap,h = int(r['gap']),int(r['history'])
            r['attention_rel'] = mean(by_case[r['anchor'],r['gap'],r['history'],name])
            groups[h,gap,name].append(r)
    summary = []
    keys = ('attention_rel','future_cfg','safe_fraction','future_k','future_v',
            'rho_cfg','rho_k','rho_v','rho_same_layer')
    for (h,gap,name),cases in sorted(groups.items()):
        stats = {k:mean(float(r[k]) for r in cases) if cases[0][k]!='' else '' for k in keys}
        summary.append(dict(history=h,gap=gap,policy=name,**stats))
    with (folder/'summary.csv').open('w',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    html = ['''<!doctype html><meta charset="utf-8"><title>Horse · Historical KV change</title>
<style>body{font:16px system-ui;color:#183155;max-width:1100px;margin:32px auto;padding:14px}
td,th{padding:6px 13px;text-align:right;border-bottom:1px solid #ddd}
td:first-child{text-align:left}th{background:#edf3fa}details{margin:16px 0}
summary{cursor:pointer}h2{margin-top:36px}</style>
<h1>Do stable keys and values stay stable?</h1>
<p>Horse · Seed 42 · 25% of KV replaced · 512 held-out queries. Each layer score
chooses the same tokens for every attention layer and both guidance branches.</p>
<p>Lower is better for both errors. The green cells beat historical CFG on
the metric shown. Layer numbers identify the source of the selection signal.</p>''']
    for h in sorted({r['history'] for r in summary}):
        html.append(f'<h2>{h}-step history</h2>')
        by_name = defaultdict(list)
        for row in summary:
            if row['history']==h:
                by_name[row['policy']].append(row)
        fixed = ['random','history_cfg','k_mean','v_mean']
        for key,title,fmt in [('attention_rel','Attention error on other tokens','.2%'),
                              ('future_cfg','Guided output error on cached tokens','.4f')]:
            layers = sorted((name for name in by_name if name not in fixed),
                            key=lambda name: mean(x[key] for x in by_name[name]))
            html.append('<h3>'+title+'</h3>')
            for names in [fixed+layers[:3],layers]:
                expand = names is layers
                if expand:
                    html.append('<details><summary>All individual layers, sorted by average error</summary>')
                html.append('<table><tr><th>Score</th>'+''.join(
                    f"<th>Gap {r['gap']}</th>" for r in by_name['history_cfg'])+'</tr>')
                for name in names:
                    html.append(f'<tr><td>{name}</td>')
                    for row,base in zip(by_name[name],by_name['history_cfg']):
                        color = '#daf4e8' if row[key]<base[key] else 'white'
                        html.append(f'<td style="background:{color}">'+format(row[key],fmt)+'</td>')
                    html.append('</tr>')
                html.append('</table>')
                if expand:
                    html.append('</details>')
    html.append('<p>Exploratory layer ranking on one dense generation. The two tables can have different winners. No live cache speedup is measured.</p>')
    (folder/'report.html').write_text(''.join(html),encoding='utf-8')
    return summary


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
