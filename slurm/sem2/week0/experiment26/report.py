"""Combine recorded activity with per-step timings after generation."""
import csv
import json
import sys
from pathlib import Path


def report(root):
    with (root / "activity.csv").open() as f:
        rows = list(csv.DictReader(f))
    timings = json.loads((root / "perf.json").read_text())["denoise_steps_ms"]
    ms = {r["step"] + 1: r["duration_ms"] for r in timings}
    if len(rows) != 50 or set(ms) != set(range(1, 51)):
        raise ValueError("Expected 50 denoising steps")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="420">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#19334a">',
           '<text x="42" y="46" font-size="26">Tokens refreshed per denoising step</text>']
    for pct in (0, 25, 50, 75, 100):
        y = 352 - 2.6*pct
        svg.append(f'<text x="24" y="{y+6}">{pct}%</text>'
                   f'<path d="M80 {y} h1000" stroke="#dde5ed"/>')
    for i, row in enumerate(rows, 1):
        if int(row["step"]) != i:
            raise ValueError("Unexpected step order")
        row["duration_ms"] = ms[i]
        h = 260 * float(row["fraction"])
        color = "#9aaec5" if int(row["forced"]) else "#007761"
        x = 82 + 20*(i-1)
        svg.append(f'<rect x="{x}" y="{352-h}" width="16" height="{h}" fill="{color}"/>')
        if i == 1 or i % 5 == 0:
            svg.append(f'<text x="{x+8}" y="380" text-anchor="middle">{i}</text>')
    (root / "refresh.svg").write_text("\n".join(svg + ["</g></svg>"]))
    with (root / "steps.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats = json.loads((root / "metrics.json").read_text())
    print(f"Refreshed {stats['active_fraction']:.2%} of tokens. Denoising took {sum(ms.values())/1000:.2f}s.")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
