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


def summarize(root):
    results = []
    for case in ("horse", "harp", "street"):
        for alpha in ("0.5", "1"):
            folder = root / case / ("alpha_" + alpha)
            stats = json.loads((folder / "metrics.json").read_text())
            prompt = (folder / "prompt.txt").read_text().strip()
            seed = int((folder / "seed.txt").read_text())
            if (stats["alpha"] != float(alpha) or seed != 42
                    or stats["lambda_value"] != {"0.5": 0.02225, "1": 0.0046661}[alpha]
                    or not stats["mode"].startswith("relative_historical_cfg_")):
                raise ValueError(f"Unexpected sweep settings in {folder}")
            if alpha == "0.5":
                first_prompt = prompt
            elif prompt != first_prompt:
                raise ValueError(f"Mismatched prompt in {folder}")
            with (folder / "steps.csv").open() as fp:
                rows = list(csv.DictReader(fp))
            if len(rows) != 50:
                raise ValueError(f"Incomplete generation in {folder}")
            results.append(dict(case=case, prompt=prompt, seed=seed, **stats,
                                denoise_s=sum(float(r["duration_ms"]) for r in rows)/1000,
                                video=f"{case}/alpha_{alpha}/video.mp4"))
    with (root / "summary.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(f"{row['case']:6} alpha={row['alpha']}  {row['active_fraction']:.2%} refreshed"
              f"  {row['denoise_s']:.2f}s")


if __name__ == "__main__":
    if sys.argv[1] == "--sweep":
        summarize(Path(sys.argv[2]))
    else:
        report(Path(sys.argv[1]))
