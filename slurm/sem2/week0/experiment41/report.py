"""Offline report, no plotting dependencies."""
import csv
import html
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
labels = {"dense": "Dense", "original": "A · Original cache",
          "perfect_kv": "B · Fresh KV", "perfect_output": "C · Fresh skipped outputs"}
colors = ["#334155", "#b24413", "#007972", "#7141b3"]
page = """<!doctype html><meta charset="utf-8"><title>Experiment 41</title>
<style>body{font:17px system-ui;color:#13293f;max-width:1050px;margin:32px auto;padding:0 2%}
section{display:grid;grid-template-columns:1fr 1fr;gap:14px}video,svg{width:100%}
article{font-weight:bold}button{padding:8px 16px}svg{font-size:14px}</style>
<h1>Experiment 41 · Cache error sources</h1>"""
page += html.escape((root/"prompt.txt").read_text()) + " · Seed 42"
page += """<p><button onclick="document.querySelectorAll('video').forEach(v=>{
v.currentTime=0;v.play()})">Replay all</button></p><section>"""
data = {}
mask = np.load(root/"original"/"selected.npy")
for (mode, name), color in zip(labels.items(), colors):
    folder = root/mode
    stats = json.loads((folder/"metrics.json").read_text())
    with (folder/"steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 50 or not (folder/"video.mp4").stat().st_size:
        raise ValueError(mode)
    if mode != "dense":
        if not np.array_equal(mask, np.load(folder/"selected.npy")):
            raise ValueError("Mask mismatch")
        data[mode] = rows
    page += (f'<article style="color:{color}">{name} · final latent error '
             f'{stats["final_latent_rel"]:.2%}<video controls muted src="{mode}/video.mp4">'
             '</video></article>')
page += f"</section><p>Original mask · {mask.mean():.1%} active across 50 steps. "
page += "B and C replay the same decisions. Their diagnostic costs do not measure speed.</p>"
for key, title in [("latent_rel", "Latent divergence after each solver step"),
                   ("active_rel", "Active token CFG error"),
                   ("inactive_rel", "Skipped token CFG error")]:
    page += f"<h2>{title}</h2>"
    if key == "latent_rel":
        page += "<p>Relative L1 against the independent dense trajectory.</p>"
    else:
        page += "<p>Relative L1 against dense on each run’s own input. Empty groups have no points.</p>"
    high = max([.001]+[float(r[key]) for rows in data.values() for r in rows if r[key]])
    page += '<svg viewBox="0 0 960 268">'
    for j in range(5):
        y = 210-48*j
        page += f'<path d="M80 {y} H935" stroke="#dae1eb"/><text x="0" y="{y+5}">{high*j/4:.2%}</text>'
    for step in [1,10,20,30,40,50]:
        page += f'<text x="{75+(step-1)*17}" y="230">{step}</text>'
    for j, (mode, rows) in enumerate(data.items(), 1):
        color = colors[j]
        page += f'<text x="{80+270*(j-1)}" y="260" fill="{color}">{labels[mode]}</text>'
        cmd = "M"
        path = ""
        for i, row in enumerate(rows):
            if not row[key]:
                cmd = "M"
                continue
            x, y = 80+i*17, 210-192*float(row[key])/high
            path += f"{cmd}{x} {y:.2f} "
            cmd = "L"
            page += f'<circle cx="{x}" cy="{y}" r="2" fill="{color}"/>'
        page += f'<path d="{path}" stroke="{color}" stroke-width="2" fill="none"/>'
    page += "</svg>"
(root/"report.html").write_text(page, encoding="utf-8")
