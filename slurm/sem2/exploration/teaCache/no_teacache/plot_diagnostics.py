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


VELOCITY_CAP = 0.1


def mosaic(values, grid):
    frames, h, w = grid
    cols = min(3, frames)
    rows = math.ceil(frames / cols)
    canvas = np.full((rows * (h + 2) - 2, cols * (w + 2) - 2), np.nan)
    for i, frame in enumerate(values.reshape(grid)):
        y, x = (i // cols) * (h + 2), (i % cols) * (w + 2)
        canvas[y:y+h, x:x+w] = frame
    return canvas


def comparisons(folder, cfg, data):
    limits = {"velocity": VELOCITY_CAP, "sensitivity": 1.0}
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
        fig.colorbar(image, ax=ax, shrink=.8, extend="max" if key == "velocity" else "neither")
        notes.append(ax.text(.5, .5, "", ha="center", va="center", transform=ax.transAxes))
    heading = fig.suptitle("", fontsize=16, weight="bold")
    fig.supxlabel(f"{grid[0]} latent frames per panel, left to right, then top to bottom"
                  f"   /   Velocity scale capped at {VELOCITY_CAP:g}   /   Sensitivity capped at 1", fontsize=10)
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
        ("Sensitivity (each token capped at 1)", "Relative velocity change", "Timestep change"),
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
    axes[0].set_ylim(0, 1.04)
    axes[0].set_yticks(np.linspace(0, 1, 6))
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=20))
    axes[-1].set_xlabel("Denoising step"
                        "     /     Missing points are undefined")
    fig.savefig(folder / "sensitivity_stats.png", dpi=160)

    # Cap the displayed statistics only. Preserve the measured token velocities.
    ax = axes[1]
    ax.set_title(f"Relative velocity change (display capped at {VELOCITY_CAP:g})",
                 loc="left", weight="bold")
    for line in ax.lines:
        line.set_ydata(np.minimum(line.get_ydata(), VELOCITY_CAP))
        line.set_clip_on(False)
    ax.set_yticks(np.linspace(0, VELOCITY_CAP, 6))
    ax.set_ylim(0, VELOCITY_CAP)
    fig.savefig(folder / "sensitivity_stats_velocity_capped.png", dpi=160)
    fig.clear()


def comparisons_by_frame(folder, cfg, data):
    """Show each frame across all steps, with matching velocity and sensitivity rows."""
    from matplotlib import colormaps, get_data_path
    from PIL import Image, ImageDraw, ImageFont

    out = folder / "comparisons_by_frame"
    out.mkdir(exist_ok=True)
    frames, height, width = cfg["latent_patch_grid"]
    steps = data["step"]
    metrics = (("velocity", "Velocity", VELOCITY_CAP), ("sensitivity", "Sensitivity", 1.0))
    shape = (len(steps), frames, height, width)
    maps = {key: data[key].reshape(shape) for key, _, _ in metrics}
    scale = max(1, round(260 / width))
    w, h = width * scale, height * scale
    dx, dy = w + 18, 2 * h + 90
    cols = min(10, len(steps))
    size = (max(2400, 210 + cols * dx), 180 + dy * math.ceil(len(steps) / cols))
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 42)
    bold = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 23)
    text = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
    ink, muted = "#172e47", "#46566c"
    cmap = colormaps["inferno"]
    ramp = cmap(np.linspace(0, 1, 501), bytes=True)[:, :3]
    legend = Image.fromarray(np.repeat(ramp[None], 22, axis=0))

    for frame in range(frames):
        page = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(page)
        draw.text((40, 28), f"No TeaCache    /    Latent frame {frame+1:02d} of {frames}",
                  ink, title)
        draw.text((40, 96), f"Wan 2.1 1.3B    /    {width} Ã— {height} tokens    /    "
                  "Each column pairs the same denoising step", muted, text)
        for j, label in enumerate(("Relative velocity change", "Sensitivity")):
            x = size[0] - 1160 + j * 600
            draw.text((x, 22), label, ink, bold)
            page.paste(legend, (x, 62))
            for k in range(6):
                draw.text((x + 100*k, 93), f"{metrics[j][2]*k/5:g}", muted, text, anchor="ma")

        for index, step in enumerate(steps):
            row, col = divmod(index, cols)
            x, y = 190 + col * dx, 164 + row * dy
            draw.text((x + w//2, y), f"Step {step:02d}", ink, bold, anchor="ma")
            for j, (key, label, cap) in enumerate(metrics):
                top = y + 36 + j * (h + 10)
                if col == 0:
                    draw.text((24, top + h//2), label, muted, bold, anchor="lm")
                values = maps[key][index, frame]
                if not np.isfinite(values).any():
                    draw.rectangle((x, top, x+w-1, top+h-1), fill="#edf1f6")
                    note = "No prior step" if index == 0 else "Undefined"
                    draw.text((x+w//2, top+h//2), note, muted, text, anchor="mm")
                    continue
                rgb = cmap(np.clip(values / cap, 0, 1), bytes=True)[..., :3]
                tile = Image.fromarray(rgb).resize((w, h), Image.Resampling.NEAREST)
                page.paste(tile, (x, top))
        page.save(out / f"frame_{frame+1:02d}.png", compress_level=3)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--frames-only", action="store_true",
                        help="Generate only comparisons_by_frame, keeping other plots intact")
    args = parser.parse_args()
    paths = sorted({p for root in args.folders for p in root.rglob("diagnostics.npz")})
    if not paths:
        parser.error("No diagnostics.npz found")
    for path in paths:
        cfg = json.loads(path.with_suffix(".json").read_text())
        if cfg.get("enable_teacache") is not False:
            raise ValueError(f"{path}: expected a no-TeaCache diagnostics folder")
        with np.load(path, allow_pickle=False) as archive:
            if any(np.any(archive[k] != "full") for k in ("cond_mode", "uncond_mode")):
                raise ValueError(f"{path}: unexpected cached branch")
            data = dict(archive)
        # Older runs stored unclipped maps and statistics. Cap tokens first.
        sensitivity = np.minimum(data["sensitivity"], 1.0)
        data["sensitivity"] = sensitivity
        data["sensitivity_mean"] = sensitivity.mean(axis=1)
        data["sensitivity_median"] = np.median(sensitivity, axis=1)
        if not args.frames_only:
            summary(path.parent, cfg, data)
            comparisons(path.parent, cfg, data)
        comparisons_by_frame(path.parent, cfg, data)
        print(f"Saved plots in {path.parent}")


if __name__ == "__main__":
    main()
