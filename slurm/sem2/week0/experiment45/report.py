"""Compare the Street sweep to saved Experiment 43 results."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def report(root, old):
    names = ["0.09", "0.08", "0.07"]
    inputs = ["metrics.json", "steps.csv", "refresh.svg", "video.mp4"]
    if (old/"dense"/"final.npy").is_file():
        for filename in ("prompt.txt", "seed.txt", "schedule.txt"):
            if (root/filename).read_text().strip() != (old/filename).read_text().strip():
                raise ValueError(f"Experiment 43 mismatch in {filename}")
        for src, dest in [("dense", "dense"), ("raw_e0", "0.10")]:
            (root/dest).mkdir(exist_ok=True)
            for f in inputs + (["final.npy"] if src == "dense" else []):
                shutil.copyfile(old/src/f, root/dest/f)
    dense = root/"dense"/"final.npy"
    ref = None
    if dense.exists():
        ref = np.load(dense)
        names = ["dense", "0.10"] + names
    else:
        print("No archived reference on scratch. Run report.py again with the local Experiment 43 folder.")
    summary, panels = [], []
    for name in names:
        path = root/name
        stats = json.loads((path/"metrics.json").read_text())
        if name != "dense" and stats["token_threshold"] != float(name):
            raise ValueError(f"Threshold mismatch in {name}")
        with (path/"steps.csv").open() as f:
            rows = list(csv.DictReader(f))
        if [int(r["step"]) for r in rows] != list(range(1,51)):
            raise ValueError(name)
        seconds = sum(float(r["duration_ms"]) for r in rows)/1000
        if name == "dense":
            baseline = seconds
        if ref is not None and name not in ("dense","0.10"):
            x = np.load(path/"final.npy")
            if x.shape != ref.shape:
                raise ValueError("Unexpected latent shape")
            stats["final_latent_rel"] = float(np.abs(x-ref).sum()/np.abs(ref).sum())
            (path/"metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        summary.append(dict(run=name, active=stats["active_fraction"],
                            early=sum(float(r["fraction"]) for r in rows[5:15])/10,
                            denoise_s=seconds, speedup=baseline/seconds if ref is not None else None,
                            latent_error=stats["final_latent_rel"], peak_gib=stats["peak_allocated_gib"]))
        panels.append(f'<article><h2>{name}</h2><video muted controls src="{name}/video.mp4"></video>'
                      f'<img src="{name}/refresh.svg"></article>')
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    page="""<!doctype html><meta charset="utf-8"><title>Street threshold sweep</title>
<style>body{font:17px system-ui;color:#132f42;max-width:1120px;margin:32px auto}
td,th{padding:10px;border-bottom:1px solid #dde5ed;text-align:right}
section{display:grid;grid-template-columns:1fr 1fr;gap:20px}video,img,table{width:100%}
button{padding:8px 16px}</style><h1>Experiment 45 · Street</h1>
<p>Seed 42 · Linear e0 · Five warmup steps. Early activity covers steps 6–15.
Dense and 0.10 are archived runs when available. Speedups compare separate jobs.</p>
<table><tr><th>Run</th><th>Active</th><th>Early</th><th>Denoising</th>
<th>Speedup</th><th>Latent relative L1</th></tr>"""
    for r in summary:
        speed = '—' if r['speedup'] is None else f'{r["speedup"]:.2f}×'
        error = '—' if r['latent_error'] is None else f'{r["latent_error"]:.2%}'
        page += (f'<tr><td>{r["run"]}</td><td>{r["active"]:.1%}</td><td>{r["early"]:.1%}</td>'
                 f'<td>{r["denoise_s"]:.2f}s</td><td>{speed}</td><td>{error}</td></tr>')
    page += """</table><p><button onclick="document.querySelectorAll('video').forEach(v=>{
v.currentTime=0;v.play()})">Replay all</button></p><section>"""+"".join(panels)+"</section>"
    (root/"report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
