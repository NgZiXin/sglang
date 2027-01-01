"""Plot mean and median clamped sensitivity. Requires numpy and matplotlib.

python plot_sensitivity_stats.py path/to/sensitivity.npz
python plot_sensitivity_stats.py path/to/experiment9 path/to/experiment10

The x-axis shows the state AFTER each denoising step. The final update
is a measurement only. No sensitivity is inferred before warmup ends.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def plot(path, warmup=None, total=None):
    config = path.with_name("config.json")
    cfg = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    if warmup is None:
        warmup = cfg.get("warmup_steps", 10)
    if total is None:
        total = cfg.get("num_inference_steps", 50)

    with np.load(path, allow_pickle=False) as data:
        initial = data["s_clamped"].reshape(-1)
        steps = np.array([warmup, *data.get("recalib_steps", [])], dtype=int)
        updates = data.get("recalib_s_clamped", np.empty((0, initial.size)))
        if updates.shape != (len(steps) - 1, initial.size):
            raise ValueError(f"{path}: inconsistent recalibration steps and maps")
        maps = np.vstack((initial, updates))
    if not initial.size or not np.isfinite(maps).all():
        raise ValueError(f"{path}: empty or non-finite sensitivity values")
    if warmup < 1 or steps[-1] > total or np.any(np.diff(steps) <= 0):
        raise ValueError(f"{path}: check warmup, recalibration and total steps")

    run = next((p.name for p in path.parents if p.name.startswith("experiment")), "")
    threshold = f"Threshold {cfg['tau']}" if "tau" in cfg else path.parent.name
    mode = "Fixed after warmup" if len(steps) == 1 else "Online recalibration"
    fig = Figure(figsize=(12, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title("Token sensitivity after each denoising step", loc="left",
                 weight="bold", pad=32, fontsize=17)
    ax.text(0, 1.035, "   /   ".join(filter(None, [run, threshold, mode])),
            transform=ax.transAxes, color="#46566c")
    ax.axvspan(0, warmup, color="#eef2f7")
    ax.text(warmup / 2, 0.5, "Warmup", rotation=90, ha="center", va="center",
            transform=ax.get_xaxis_transform(), color="#52647c")

    # Carry the last estimate forward without inventing intermediate measurements.
    for label, values, color, marker, style in (
        ("Mean", maps.mean(axis=1, dtype=np.float64), "#254b85", "o", "-"),
        ("Median", np.median(maps, axis=1), "#bc5015", "s", "--"),
    ):
        ax.step(np.r_[steps, total], np.r_[values, values[-1]], where="post",
                color=color, linestyle=style, lw=2.2, label=label)
        ax.scatter(steps, values, color=color, marker=marker, s=38, zorder=3)
    ax.set(xlim=(0, total + 0.6), ylim=(0, max(1, float(maps.max())) * 1.04),
           xlabel="Completed denoising step", ylabel="Clamped sensitivity")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    if len(steps) <= 12:
        ax.set_xticks(sorted({1, *steps, total}))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde4ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncols=2, frameon=False)
    output = path.with_name("sensitivity_stats.png")
    fig.savefig(output, dpi=180)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="NPZ files or run folders")
    parser.add_argument("--warmup", type=int, help="Override warmup length (default 10 without config)")
    parser.add_argument("--steps", type=int, help="Override total steps (default 50 without config)")
    args = parser.parse_args()
    for path in args.inputs:
        files = sorted(path.rglob("sensitivity.npz")) if path.is_dir() else [path]
        if not files or not path.exists():
            parser.error(f"No sensitivity.npz found at {path}")
        for file in files:
            plot(file, args.warmup, args.steps)


if __name__ == "__main__":
    main()
