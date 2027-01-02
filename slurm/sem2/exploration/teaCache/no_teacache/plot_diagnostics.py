"""Plot saved diagnostics for Wan runs without TeaCache.

python plot_diagnostics.py path/to/job_folder
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def mosaic(values, grid):
    frames, h, w = grid
    cols = min(3, frames)
    rows = math.ceil(frames / cols)
    canvas = np.full((rows * (h + 2) - 2, cols * (w + 2) - 2), np.nan)
    for i, frame in enumerate(values.reshape(grid)):
        y, x = (i // cols) * (h + 2), (i % cols) * (w + 2)
        canvas[y:y+h, x:x+w] = frame
    return canvas


def comparisons(folder, cfg, data, limits):
    out = folder / "comparisons"
    out.mkdir(exist_ok=True)
    grid = cfg["latent_patch_grid"]
    fig = Figure(figsize=(13, 10), layout="constrained")
    axes = fig.subplots(1, 2)
    images, notes = [], []
    for ax, key, label in zip(axes, ("velocity", "sensitivity"),
                              ("Relative velocity change", "Sensitivity")):
        image = ax.imshow(mosaic(data[key][0], grid), cmap="inferno", interpolation="nearest",
                          vmin=0, vmax=limits[key])
        images.append(image)
        ax.set_axis_off()
        ax.set_title(label, fontsize=15, weight="bold", pad=10)
        fig.colorbar(image, ax=ax, shrink=.8, extend="max")
        notes.append(ax.text(.5, .5, "", ha="center", va="center", transform=ax.transAxes))
    heading = fig.suptitle("", fontsize=16, weight="bold")
    fig.supxlabel(f"{grid[0]} latent frames per panel, left to right, then top to bottom"
                  "   /   Fixed scales capped at the pooled 99th percentile", fontsize=10)
    for i, step in enumerate(data["step"]):
        cm, um = data["cond_mode"][i], data["uncond_mode"][i]
        mode = cm if cm == um else f"cond {cm}, uncond {um}"
        delta = data["delta"][i]
        detail = f"proxy change {delta:.5g}" if i else "no previous step"
        heading.set_text(f"Wan 2.1 1.3B    /    No TeaCache    /    "
                         f"Step {step:02d}    /    {mode}    /    {detail}")
        for j, key in enumerate(("velocity", "sensitivity")):
            values = data[key][i]
            images[j].set_data(mosaic(values, grid))
            notes[j].set_text("" if np.isfinite(values).any() else
                              ("No previous step" if not i else "No positive proxy change"))
        fig.savefig(out / f"step_{step:02d}.png", dpi=140)
    fig.clear()


def summary(folder, cfg, data):
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    steps = data["step"]
    fig.suptitle(f"Wan 2.1 1.3B    /    No TeaCache    /    Consecutive steps",
                 fontsize=17, weight="bold")
    for ax, title, series in zip(axes,
        ("Sensitivity (unclipped)", "Relative velocity change", "Timestep change"),
        ((("sensitivity_mean", "Mean"), ("sensitivity_median", "Median")),
         (("velocity_mean", "Mean"), ("velocity_median", "Median")),
         (("temb_rel_l1", "Embedding"), ("timestep_proj_rel_l1", "Projection"),
          ("delta", "Rescaled proxy")))):
        for (key, label), color, marker in zip(series, ("#244f89", "#c45323", "#008376"), "os^"):
            ax.plot(steps, data[key], color=color, marker=marker, ms=3, lw=1.6, label=label)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylim(bottom=0)
        ax.set_xlim(.5, len(steps) + .5)
        ax.grid(axis="y", color="#dce2ea")
        ax.spines[:].set_visible(False)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=20))
    axes[-1].set_xlabel("Denoising step"
                        "     /     Missing points are undefined")
    fig.savefig(folder / "sensitivity_stats.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    paths = sorted({p for root in args.folders for p in root.rglob("diagnostics.npz")})
    if not paths:
        parser.error("No diagnostics.npz found")
    runs = []
    for path in paths:
        cfg = json.loads(path.with_suffix(".json").read_text())
        if cfg.get("enable_teacache") is not False:
            raise ValueError(f"{path}: expected a no-TeaCache diagnostics folder")
        with np.load(path, allow_pickle=False) as archive:
            if any(np.any(archive[k] != "full") for k in ("cond_mode", "uncond_mode")):
                raise ValueError(f"{path}: unexpected cached branch")
            runs.append((path.parent, cfg, dict(archive)))
    limits = {}
    for key in ("velocity", "sensitivity"):
        values = np.concatenate([data[key].ravel() for _, _, data in runs])
        valid = values[np.isfinite(values)]
        limits[key] = (float(np.percentile(valid, 99)) or 1.0) if valid.size else 1.0
    for folder, cfg, data in runs:
        summary(folder, cfg, data)
        comparisons(folder, cfg, data, limits)
        print(f"Saved plots in {folder}")


if __name__ == "__main__":
    main()
