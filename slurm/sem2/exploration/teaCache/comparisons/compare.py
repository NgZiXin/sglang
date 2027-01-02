"""Compare decoded videos against the uncached output for the same prompt."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from benchmark import PROMPTS, SEED, THRESHOLDS, cases, directory, timing


def ssim(x, y):
    """Mean channel SSIM, valid 7x7 uniform windows and sample covariance."""
    def avg(a):
        return cv2.blur(a, (7, 7))[3:-3, 3:-3]

    ux, uy = avg(x), avg(y)
    vx = (avg(x*x) - ux*ux) * (49/48)
    vy = (avg(y*y) - uy*uy) * (49/48)
    cov = (avg(x*y) - ux*uy) * (49/48)
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    luminance = (2*ux*uy + c1) / (ux*ux + uy*uy + c1)
    return float(np.mean(luminance * (2*cov + c2) / (vx + vy + c2)))


def frames(path):
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened() or not math.isclose(reader.get(cv2.CAP_PROP_FPS), 16, abs_tol=.01):
            raise ValueError(f"{path}: cannot read 16 fps video")
        for i in range(81):
            ok, frame = reader.read()
            if not ok or frame.shape != (480, 832, 3):
                raise ValueError(f"{path}: missing or invalid frame {i+1}")
            yield frame
        if reader.read()[0]:
            raise ValueError(f"{path}: more than 81 frames")
    finally:
        reader.release()


def quality(reference, candidate):
    mse, scores, temporal = [], [], []
    previous = None
    for a, b in zip(reference, candidate, strict=True):
        x, y = a.astype(np.float64), b.astype(np.float64)
        error = x - y
        mse.append(np.mean(error**2))
        scores.append(ssim(x, y))
        if previous is not None:
            temporal.append(np.abs(error - previous).mean() / 255)
        previous = error
    m = np.mean(mse)
    return dict(psnr_db=10*math.log10(255**2 / m) if m else math.inf,
                ssim=mean(scores), temporal_mae=mean(temporal))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(root):
    results = {}
    for case in cases():
        folder = directory(root, *case)
        if not (folder / "complete.json").is_file():
            raise ValueError(f"Incomplete case {folder}")
        key, method, tau = case
        results[case] = dict(prompt=key, seed=SEED, method=method, threshold=tau, **timing(folder))

    paired = []
    for key in PROMPTS:
        print(f"Scoring {key}", flush=True)
        full = results[key, "full", ""]
        full.update(speedup_vs_full=1., psnr_db="", ssim="", temporal_mae="")
        reference = list(frames(root / key / "full/video.mp4"))
        for tau in THRESHOLDS:
            vanilla = results[key, "vanilla", tau]
            token = results[key, "tokenwise", tau]
            for row in (vanilla, token):
                folder = directory(root, key, row["method"], tau)
                row.update(speedup_vs_full=full["denoise_s"] / row["denoise_s"],
                           **quality(reference, frames(folder / "video.mp4")))
            paired.append(dict(prompt=key, threshold=tau,
                               token_speedup_vs_vanilla=vanilla["denoise_s"]/token["denoise_s"],
                               seconds_saved=vanilla["denoise_s"]-token["denoise_s"],
                               delta_psnr_db=(0. if token["psnr_db"] == vanilla["psnr_db"]
                                              else token["psnr_db"]-vanilla["psnr_db"]),
                               delta_ssim=token["ssim"]-vanilla["ssim"],
                               delta_temporal_mae=token["temporal_mae"]-vanilla["temporal_mae"]))
    summary = []
    for method, tau in dict.fromkeys((m, t) for _, m, t in cases()):
        group = [results[p, method, tau] for p in PROMPTS]
        metrics = {field: mean(r[field] for r in group) if value != "" else ""
                   for field, value in group[0].items()
                   if field not in ("prompt", "seed", "method", "threshold")}
        summary.append(dict(method=method, threshold=tau, prompts=len(group), **metrics))
    write(root / "runs.csv", list(results.values()))
    write(root / "paired.csv", paired)
    paired_means = []
    for tau in THRESHOLDS:
        group = [r for r in paired if r["threshold"] == tau]
        paired_means.append(dict(threshold=tau, **{
            field: mean(r[field] for r in group) for field in group[0]
            if field not in ("prompt", "threshold")
        }))
    write(root / "paired_summary.csv", paired_means)
    write(root / "summary.csv", summary)
    print((root / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
