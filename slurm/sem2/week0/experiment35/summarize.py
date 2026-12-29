"""Compare measured work, refresh timing and speedup after each generation."""
import csv
import json
import sys
from pathlib import Path


def summarize(root):
    rows = []
    for folder in [root/"dense", *sorted(p for p in root.iterdir() if p.name != "dense")]:
        if not (folder/"steps.csv").exists():
            continue
        stats = json.loads((folder/"metrics.json").read_text())
        with (folder/"steps.csv").open() as fp:
            steps = list(csv.DictReader(fp))
        if (stats["policy"] != folder.name or len(steps) != 50
                or int((folder/"seed.txt").read_text()) != 42
                or [int(s["step"]) for s in steps if int(s["fraction"])] != stats["refresh_steps"]):
            raise ValueError(f"Unexpected results in {folder}")
        times = [float(s["duration_ms"])/1000 for s in steps]
        if folder.name == "dense":
            reference = sum(times)
        row = dict(**stats, denoise_s=sum(times), after_first_s=sum(times[1:]),
                   speedup=reference/sum(times),
                   video=f"{folder.name}/video.mp4")
        for lo,hi in [(5,8),(9,15),(16,30),(31,42),(43,48)]:
            row[f"refresh_{lo}_{hi}"] = sum(float(s["fraction"]) for s in steps[lo-1:hi])/(hi-lo+1)
        rows.append(row)
        print(f"{folder.name}  {row['active_fraction']:.2%} refreshed  "
              f"{row['denoise_s']:.2f}s  {row['speedup']:.2f}x")
    with (root/"summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
