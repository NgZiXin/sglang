"""Summarize measured denoising times and compare the generated videos."""
import csv
import html
import json
import sys
from pathlib import Path


def report(root):
    prompt = html.escape((root/"prompt.txt").read_text().strip())
    page = """<!doctype html><meta charset="utf-8"><title>Experiment 44</title>
<style>body{font:17px system-ui;color:#15354a;max-width:1100px;margin:32px auto;padding:0 2%}
section{display:grid;grid-template-columns:1fr 1fr;gap:16px}video,img,table{width:100%}
td,th{padding:9px;text-align:right;border-bottom:1px solid #ccdadd}
button{padding:9px 16px}td:first-child,th:first-child{text-align:left}</style>
<h1>Experiment 44 · RSS of raw e0 changes</h1>""" + prompt + " · Seed 42"
    table = """<table><tr><th>Run</th><th>Full</th><th>Partial</th><th>Reuse</th>
<th>Active</th><th>Denoise</th><th>Speedup</th><th>Latent error</th></tr>"""
    panels, summary = [], []
    for name in ("dense", "rss"):
        folder = root/name
        stats = json.loads((folder/"metrics.json").read_text())
        with (folder/"steps.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 50 or stats["policy"] != name:
            raise ValueError(name)
        if name == "rss":
            page += f' · {stats["warmup"]} warmup steps · CFG error threshold 0.10'
        times = [float(r["duration_ms"])/1000 for r in rows]
        if name == "dense":
            reference = sum(times)
        partial = [float(r["fraction"]) for r in rows if r["decision"] == "partial"]
        speedup = reference/sum(times)
        summary.append(dict(policy=name, warmup=stats["warmup"], full=stats["full_steps"], partial=len(partial),
                            reuse=stats["reuse_steps"], active_fraction=stats["active_fraction"],
                            partial_mean=sum(partial)/len(partial) if partial else None,
                            denoise_s=sum(times), after_first_s=sum(times[1:]), speedup=speedup,
                            final_latent_rel=stats["final_latent_rel"],
                            peak_gib=stats["peak_allocated_gib"]))
        table += (f'<tr><td>{name}</td><td>{stats["full_steps"]}</td><td>{len(partial)}</td>'
                  f'<td>{stats["reuse_steps"]}</td><td>{stats["active_fraction"]:.1%}</td>'
                  f'<td>{sum(times):.2f}s</td><td>{speedup:.2f}×</td>'
                  f'<td>{stats["final_latent_rel"]:.2%}</td></tr>')
        panels.append(f'<article><h3>{name}</h3><video controls muted src="{name}/video.mp4">'
                      f'</video><img src="{name}/refresh.svg"></article>')
    page += table + """</table><p>Counts show actual refresh decisions. Active is the measured token
fraction across all steps. Latent error is final relative L1 against dense.</p>
<button onclick="document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})">
Replay all</button><section>""" + "".join(panels) + "</section>"
    (root/"report.html").write_text(page, encoding="utf-8")
    with (root/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
