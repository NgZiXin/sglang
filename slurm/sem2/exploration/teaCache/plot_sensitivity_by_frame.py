"""Plot clamped sensitivity after each step, one PNG per latent frame.

python plot_sensitivity_by_frame.py path/to/experiment11 path/to/experiment12
Requires NumPy, Pillow and Matplotlib. Keep config.json beside sensitivity.npz.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from matplotlib import colormaps, get_data_path
from PIL import Image, ImageDraw, ImageFont


def load_sensitivity(path):
    cfg = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
    grid = tuple(cfg["latent_patch_grid"])
    total = cfg["num_inference_steps"]
    with np.load(path, allow_pickle=False) as data:
        steps = np.array([cfg["warmup_steps"], *data.get("recalib_steps", [])], dtype=int)
        initial = data["s_clamped"].reshape(-1)
        updates = data.get("recalib_s_clamped", np.empty((0, initial.size)))
        if initial.size != math.prod(grid) or updates.shape != (len(steps)-1, initial.size):
            raise ValueError(f"{path}: inconsistent grid, steps or maps")
        values = np.vstack((initial, updates))
    if steps[0] < 1 or steps[-1] > total or np.any(np.diff(steps) <= 0):
        raise ValueError(f"{path}: invalid update steps")
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError(f"{path}: invalid sensitivity")
    # Match plot_sensitivity_stats.py. An update at t is visible after step t.
    indices = np.searchsorted(steps, np.arange(1, total + 1), side="right") - 1
    maps = values[indices.clip(min=0)]
    maps[indices < 0] = np.nan
    return cfg, maps.reshape(total, *grid)


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


def plot(path):
    cfg, sensitivity = load_sensitivity(path)
    total, frames, height, width = sensitivity.shape
    run = next((p.name for p in path.parents if p.name.startswith("experiment")), "")
    output = path.parent / "sensitivity_by_frame"
    output.mkdir(exist_ok=True)
    cols = min(10, total)
    scale = max(1, math.ceil(230 / width))
    w, h = width * scale, height * scale
    dx, dy = w + 24, h + 62
    page_width = max(1850, cols * dx + 72)
    page_height = 160 + math.ceil(total / cols) * dy
    title, label, small, number = font(41, True), font(26), font(22), font(22, True)
    ink, muted = "#172e47", "#46566c"
    vmax = max(1.0, float(cfg.get("s_max") or 0), float(np.nanmax(sensitivity)))
    colors = colormaps["inferno"]
    ramp = colors(np.linspace(0, 1, 601), bytes=True)[:, :3]
    legend = Image.fromarray(np.repeat(ramp[None], 22, axis=0))

    for frame in range(frames):
        maps = sensitivity[:, frame]
        page = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(page)
        draw.text((48, 24), f"Token sensitivity after each denoising step    /    Latent frame {frame+1:02d} of {frames}",
                  ink, title)
        details = [run, f"Threshold {cfg['tau']}", f"{width} × {height} tokens",
                   f"First map at step {cfg['warmup_steps']}", "Labels show frame means"]
        draw.text((48, 92), "    /    ".join(filter(None, details)), muted, label)
        left = page_width - 680
        draw.text((left, 20), "Clamped sensitivity", ink, number)
        page.paste(legend, (left, 57))
        for k in range(5):
            draw.text((left + 150*k, 86), f"{vmax*k/4:g}", muted, small, anchor="ma")
        for index, values in enumerate(maps):
            row, col = divmod(index, cols)
            x, y = 48 + col * dx, 154 + row * dy
            draw.text((x, y), f"Step {index+1:02d}", ink, number)
            if index + 1 < cfg["warmup_steps"]:
                draw.rectangle((x, y+34, x+w-1, y+33+h), fill="#edf1f6")
                draw.text((x+w//2, y+34+h//2), "Warmup", muted, small, anchor="mm")
                continue
            draw.text((x+w, y), f"{values.mean():.3f}", muted, small, anchor="ra")
            rgb = colors(values / vmax, bytes=True)[..., :3]
            tile = Image.fromarray(rgb).resize((w, h), Image.Resampling.NEAREST)
            page.paste(tile, (x, y + 34))
        page.save(output / f"frame_{frame+1:02d}.png", compress_level=3)
    print(f"{frames} frames saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="sensitivity.npz files or run folders")
    for path in parser.parse_args().inputs:
        files = sorted(path.rglob("sensitivity.npz")) if path.is_dir() else [path]
        if not files or not path.exists():
            parser.error(f"No sensitivity.npz found at {path}")
        for file in files:
            plot(file)


if __name__ == "__main__":
    main()
